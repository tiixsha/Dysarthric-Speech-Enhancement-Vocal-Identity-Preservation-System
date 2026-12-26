"""Extra metrics for the HiFi-GAN vocoder and Whisper results. Run from the repo root.

  pairs    (branch feat/hifigan-vocoder) vocode real clips, save original + output, time it
  score    (branch feat/asr-resynthesis) PESQ, MCD, log-Mel RMSE, SECS on those pairs
  whisper  WER, accuracy, precision, recall, F1, latency from an asr_resynthesis results CSV
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

OUT = Path("data/report_metrics")


def make_pairs(a):
    from common.audio import load_audio_16k, save_audio_16k
    from common.config import PATHS
    from common.mel import compute_log_mel
    from common.speaker import ECAPASpeakerEncoder
    from hifigan_vocoder.evaluate import pick_clips
    from hifigan_vocoder.inference import HiFiGANVocoder

    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    clips = pick_clips(a.wav_dir, PATHS.vocoder_dir, a.n, 2.0)
    if not clips:
        raise SystemExit("No clips found.")
    voc = HiFiGANVocoder(PATHS.vocoder_generator_path, device="cpu")
    enc = ECAPASpeakerEncoder(device="cpu")
    rows = []
    for i, path in enumerate(clips):
        audio = load_audio_16k(path)
        mel, emb = compute_log_mel(audio), enc.encode(audio)
        t0 = time.perf_counter()
        wav = voc.vocode(mel, emb)
        ms = (time.perf_counter() - t0) * 1000
        save_audio_16k(out / f"{i:03d}_ref.wav", audio)
        save_audio_16k(out / f"{i:03d}_out.wav", wav)
        rows.append({"id": f"{i:03d}", "latency_ms": ms, "rtf": ms / 1000 / (len(wav) / 16000),
                     "source": str(path)})
    with open(out / "timing.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} pairs to {out}")


def score(a):
    from common.audio import load_audio_16k
    from common.config import PATHS
    from common.mel import compute_log_mel
    from common.speaker import ECAPASpeakerEncoder
    from evaluation.metrics import compute_mcd_dtw, compute_pesq, cosine_similarity

    out = OUT / a.name
    enc = ECAPASpeakerEncoder(pretrained_dir=PATHS.ecapa_pretrained_dir,
                              checkpoint_path=PATHS.ecapa_checkpoint_path, device="cpu")
    with open(out / "timing.csv", encoding="utf-8") as f:
        timing = list(csv.DictReader(f))
    res = {k: [] for k in ("PESQ", "MCD_dB", "logMel_RMSE", "SECS")}
    for r in timing:
        ref = load_audio_16k(out / f"{r['id']}_ref.wav")
        deg = load_audio_16k(out / f"{r['id']}_out.wav")
        try:
            p = compute_pesq(ref, deg)
        except Exception as e:  # PESQ rejects some clips
            print(f"PESQ skipped for {r['id']}: {e}")
            p = None
        if p is not None:
            res["PESQ"].append(p)
        res["MCD_dB"].append(compute_mcd_dtw(ref, deg))
        m1, m2 = compute_log_mel(ref), compute_log_mel(deg)
        n = min(m1.shape[1], m2.shape[1])
        res["logMel_RMSE"].append(float(np.sqrt(np.mean((m1[:, :n] - m2[:, :n]) ** 2))))
        res["SECS"].append(cosine_similarity(enc.encode(ref), enc.encode(deg)))
    res["latency_ms"] = [float(r["latency_ms"]) for r in timing]
    res["RTF"] = [float(r["rtf"]) for r in timing]
    print(f"\n{a.name}: {len(timing)} clips")
    for k, v in res.items():
        if v:
            print(f"{k:12s} mean {np.mean(v):8.3f}  median {np.median(v):8.3f}  n={len(v)}")
        else:
            print(f"{k:12s} not available")


def align(ref, hyp):
    """Word alignment. Returns (correct, substituted, deleted, inserted)."""
    d = [[(0, 0, 0, 0, 0)] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    # cell = (cost, C, S, D, I)
    for i in range(1, len(ref) + 1):
        d[i][0] = (i, 0, 0, i, 0)
    for j in range(1, len(hyp) + 1):
        d[0][j] = (j, 0, 0, 0, j)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            c, C, S, D, I = d[i - 1][j - 1]
            same = ref[i - 1] == hyp[j - 1]
            diag = (c + (not same), C + same, S + (not same), D, I)
            c, C, S, D, I = d[i - 1][j]
            up = (c + 1, C, S, D + 1, I)
            c, C, S, D, I = d[i][j - 1]
            left = (c + 1, C, S, D, I + 1)
            d[i][j] = min(diag, up, left, key=lambda x: (x[0], -x[1]))
    return d[-1][-1][1:]


def whisper(a):
    from evaluation.metrics import normalize_text

    with open(a.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for group in sorted({r["eval_group"] for r in rows}):
        g = [r for r in rows if r["eval_group"] == group]
        for column in ("transcript", "output_hypothesis"):
            C = S = D = I = 0
            for r in g:
                c, s, d, i = align(normalize_text(r["reference"]), normalize_text(r[column]))
                C, S, D, I = C + c, S + s, D + d, I + i
            P = C / max(C + S + I, 1)
            R = C / max(C + S + D, 1)
            print(f"\n{group} / {column}  (clips={len(g)}, reference words={C + S + D})")
            print(f"  WER (uncapped) {100 * (S + D + I) / max(C + S + D, 1):.1f}%")
            print(f"  Accuracy       {100 * C / max(C + S + D + I, 1):.1f}%")
            print(f"  Precision      {100 * P:.1f}%")
            print(f"  Recall         {100 * R:.1f}%")
            print(f"  F1             {100 * 2 * P * R / max(P + R, 1e-9):.1f}%")
        lat = [float(r["latency_ms"]) for r in g]
        print(f"  Latency: median {np.median(lat):.0f} ms, 95th percentile {np.percentile(lat, 95):.0f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--name", required=True)
    p.add_argument("--wav-dir", type=Path, default=None)
    p.add_argument("--n", type=int, default=30)
    p.set_defaults(fn=make_pairs)
    p = sub.add_parser("score")
    p.add_argument("--name", required=True)
    p.set_defaults(fn=score)
    p = sub.add_parser("whisper")
    p.add_argument("csv", type=Path)
    p.set_defaults(fn=whisper)
    args = ap.parse_args()
    args.fn(args)
