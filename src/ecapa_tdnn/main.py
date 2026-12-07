from speechbrain.inference.speaker import EncoderClassifier
import torchaudio

classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa-voxceleb"  # local cache dir
)

signal, fs = torchaudio.load("sample.wav")  # must be 16kHz mono
embeddings = classifier.encode_batch(signal)
print(embeddings.shape)  # confirm the embedding dimension