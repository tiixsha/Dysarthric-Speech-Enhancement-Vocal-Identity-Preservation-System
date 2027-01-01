"""Sentences for the text intent classifier (10 emergency classes + "none").

Emergency sentences are written by hand, because no dataset has them. The wordings in
`VAL`, `VAL_2` and `TEST` are different from those in training, so the scores show whether the
model understands a new wording, not whether it remembers a sentence.

"none" sentences come from CLINC150 (Larson et al., 2019; CC BY 3.0), which has its own
train/val/test split, plus `HARD_NONE`: ordinary sentences that use emergency words.
"""

from __future__ import annotations

import json
import random
import re
import urllib.request
from pathlib import Path

import pandas as pd

from common.config import PATHS
from intent_classifier.build_dataset import EMERGENCY_PHRASES

CLINC_URL = (
    "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
)

TRAIN: dict[str, list[str]] = {
    "Help": [
        "can you help me", "I need some help", "help me please", "somebody help me",
        "anyone please help", "I need help now", "come and help me", "help me quickly",
        "please come quickly", "I need assistance right away", "come here I need you now",
        "help help", "someone please come", "I need someone to help me", "please hurry help me",
    ],
    "Emergency": [
        "it is an emergency", "there is an emergency here", "this is urgent", "emergency please come",
        "I have an emergency", "it's a medical emergency", "call emergency services",
        "this is a real emergency", "send emergency help", "call nine one one", "call 911",
        "I need emergency help",
    ],
    "Pain": [
        "my chest hurts", "I have chest pain", "it hurts", "my stomach hurts badly",
        "I am hurting", "the pain is very bad", "I have a terrible pain", "my head hurts so much",
        "I am in a lot of pain", "my back is hurting", "the pain is getting worse",
        "I feel a sharp pain", "my leg hurts a lot", "it is very painful", "I can't stand the pain",
        "my arm hurts",
    ],
    "Fall": [
        "I have fallen", "I fell", "I fell on the floor", "I fell and I can't get up",
        "I have fallen down the stairs", "I fell in the bathroom", "I slipped and fell",
        "I just fell over", "I fell out of bed", "I can't get up", "I am on the floor",
        "I have fallen and need help", "I fell off my chair",
    ],
    "Doctor": [
        "get a doctor", "I want to see a doctor now", "please call my doctor", "find me a doctor",
        "I need to see a doctor", "send for the doctor", "call a doctor please", "bring a doctor",
        "I need the nurse", "please get the nurse", "call the nurse", "I need medical attention",
    ],
    "Ambulance": [
        "I need an ambulance", "get an ambulance", "please call an ambulance", "send an ambulance",
        "call the ambulance now", "ambulance please", "bring an ambulance quickly",
        "I need an ambulance right now", "please send the ambulance", "someone call an ambulance",
    ],
    "Hospital": [
        "take me to hospital", "I have to go to the hospital", "I need a hospital",
        "drive me to the hospital", "please take me to the hospital now", "bring me to the hospital",
        "I must go to the hospital", "get me to a hospital", "I want to go to the hospital",
        "take me to the emergency room", "hospital now please",
    ],
    "Danger": [
        "I am not safe", "it is dangerous here", "there is a fire", "the house is on fire",
        "someone is attacking me", "I am being attacked", "there is a stranger in my house",
        "call the police", "someone broke in", "I smell gas", "we are in danger", "fire fire",
        "there is smoke in the kitchen", "somebody is trying to hurt me",
    ],
    "Cannot Breathe": [
        "I can't breathe", "can't breathe", "I am not able to breathe", "it is hard to breathe",
        "I am choking", "I have trouble breathing", "I can't get air", "I can hardly breathe",
        "breathing is difficult", "I am short of breath", "I can't catch my breath",
        "help me I can't breathe", "I need air I can't breathe", "I need my inhaler",
    ],
    "Call Family": [
        "call my mother", "call my father", "call my son", "call my daughter", "call my wife",
        "call my husband", "please call my brother", "call my sister now", "phone my family",
        "tell my family to come", "I want my family", "call my mom", "call my dad",
        "contact my family", "please tell my son to come", "call my caregiver", "get my wife",
    ],
}  # fmt: skip

VAL: dict[str, list[str]] = {
    "Help": ["will somebody help me", "I really need help", "please someone help", "help me up please"],
    "Emergency": ["we need emergency help", "it is urgent please come", "emergency emergency", "this is a serious emergency"],
    "Pain": ["my chest is hurting", "I have a very bad headache and it hurts", "I am in terrible pain", "my knee hurts badly"],
    "Fall": ["I have had a fall", "I fell in the kitchen", "I tripped and fell", "I fell down and I am hurt"],
    "Doctor": ["I need my doctor", "get the doctor quickly", "please send a doctor", "somebody fetch a doctor"],
    "Ambulance": ["could you call an ambulance", "ambulance now", "please get me an ambulance", "I think I need an ambulance"],
    "Hospital": ["please bring me to hospital", "I should go to the hospital now", "take me to the nearest hospital", "I need to get to a hospital"],
    "Danger": ["I feel unsafe there is someone here", "something is burning", "there is danger", "please call the police now"],
    "Cannot Breathe": ["I cannot get any air", "I am struggling to breathe", "I can barely breathe", "my breathing is very bad"],
    "Call Family": ["phone my daughter", "please get my husband", "call my parents", "tell my brother to come here"],
}  # fmt: skip

VAL_2: dict[str, list[str]] = {
    "Help": [
        "would someone please help me", "I need a hand right now please hurry", "please I need your help now",
        "is anybody there help", "help me out here quick", "you have to help me",
    ],
    "Emergency": [
        "we've got an emergency", "come at once it's an emergency", "it's urgent", "emergency help needed",
        "please dial emergency", "this can't wait it's an emergency",
    ],
    "Pain": [
        "my stomach is killing me", "there is a stabbing pain in my chest", "ouch it really hurts",
        "I'm in agony", "my hip hurts a lot", "the pain won't stop",
    ],
    "Fall": [
        "I've fallen over", "I took a fall in the shower", "I fell from my wheelchair",
        "I'm on the ground and can't stand up", "I had a bad fall", "I slipped on the wet floor",
    ],
    "Doctor": [
        "somebody get me a doctor", "I have to see the doctor right away", "is there a doctor",
        "tell the doctor to come", "please bring the nurse here", "doctor please",
    ],
    "Ambulance": [
        "dial for an ambulance", "we need an ambulance quickly", "have an ambulance sent here",
        "where is the ambulance I need it", "ring the ambulance", "ambulance hurry",
    ],
    "Hospital": [
        "rush me to the hospital", "I need to be in hospital", "can you drive me to hospital right now",
        "let's go to the hospital quickly", "I need the emergency room", "get me to the hospital",
    ],
    "Danger": [
        "my kitchen is on fire", "a man is breaking into my house", "I don't feel safe",
        "someone is threatening me", "there's a gas leak", "watch out it's dangerous",
    ],
    "Cannot Breathe": [
        "I'm unable to breathe", "I can't breathe properly", "I'm suffocating",
        "it's getting hard to breathe", "there's something stuck in my throat", "I am out of breath and can't breathe",
    ],
    "Call Family": [
        "ring my daughter please", "get my mother on the phone", "I need to talk to my son now",
        "let my wife know to come", "call home please", "please contact my sister",
    ],
}  # fmt: skip

TEST: dict[str, list[str]] = {
    "Help": [
        "I could use some help over here", "please don't leave me I need help", "can anyone hear me I need help",
        "assist me please", "I can't do this alone please help", "help I'm stuck", "send someone to help me", "hey help",
    ],
    "Emergency": [
        "hurry this is an emergency", "treat this as an emergency", "I think this is an emergency",
        "emergency in the bedroom", "we need help urgently it's critical", "life or death please hurry",
        "dial 911 now", "tell them it's an emergency",
    ],
    "Pain": [
        "my shoulder is aching badly", "I can't bear this pain", "there's pain in my left arm",
        "my tooth hurts terribly", "I have cramps and they hurt", "it burns and hurts so bad",
        "my neck is really sore and painful", "I feel pain everywhere",
    ],
    "Fall": [
        "I fell down the steps", "I lost my balance and fell", "I toppled over in the garden",
        "I'm lying on the floor I can't get up", "I've had a nasty fall", "I fell getting out of the bath",
        "help me I fell over", "I collapsed on the floor",
    ],
    "Doctor": [
        "could you get the doctor for me", "I want the doctor to check me now", "phone the doctor",
        "I need a physician", "please let the doctor know I am ill", "take me to the doctor",
        "we need a doctor here", "I'm very sick I need a doctor",
    ],
    "Ambulance": [
        "please ring for an ambulance", "I want an ambulance to come", "ambulance to my house please",
        "get the ambulance over here", "can someone get an ambulance", "he needs an ambulance",
        "order an ambulance", "phone an ambulance quickly",
    ],
    "Hospital": [
        "I want to be taken to the hospital", "we have to get to the hospital", "please get a taxi to the hospital now",
        "hospital please", "I need to go to the ER", "I should be in the hospital",
        "carry me to the hospital", "send me to the hospital",
    ],
    "Danger": [
        "somebody is following me", "the stove caught fire", "there's an intruder", "he has a knife",
        "I'm scared someone is at the door", "this place is not safe", "the building is burning", "get the police here",
    ],
    "Cannot Breathe": [
        "I'm having difficulty breathing", "no air I can't breathe", "I'm gasping for air", "my airway is blocked",
        "I feel like I'm choking", "it's hard for me to breathe", "I'm wheezing badly", "please I cannot breathe",
    ],
    "Call Family": [
        "I want to speak to my wife", "get hold of my brother", "ask my daughter to come over",
        "please ring my mum", "can you call my uncle", "I need my husband here", "let my family know",
        "call my parents please",
    ],
}  # fmt: skip

# Ordinary sentences with emergency words, or that deny an emergency.
HARD_NONE: dict[str, list[str]] = {
    "train": [
        "I am not in pain", "I don't need a doctor", "I do not need help", "my doctor is nice",
        "my son is a doctor", "the hospital is near my house", "no pain today", "I feel no pain",
        "thank you for your help", "thanks for helping me", "it was not an emergency", "I like fall colors",
        "the leaves fall in autumn", "my family is coming for dinner", "I love my family",
        "she works at the hospital", "I saw an ambulance on the road", "the doctor said I am fine",
        "I am breathing fine", "I can breathe well now", "take a deep breath", "my daughter called me yesterday",
        "my sister called this morning", "I fell asleep on the sofa", "prices fell last week",
        "the movie was about a fire", "he is a fire fighter", "the pain is gone", "it does not hurt anymore",
        "I had a doctor's appointment last week", "I watched a hospital show on television",
        "can you help me with the dishes", "help yourself to some tea", "the emergency exit is on the left",
        "I am safe", "there is no danger", "don't call an ambulance", "no need to call my family",
        "my brother is visiting on Sunday", "my mother makes good tea", "the snow is falling",
        "she fell in love", "the nurse was kind to me", "he helped me yesterday",
        "I called my wife this morning", "the police station is far away", "we had a fire drill at school",
        "I need a glass of water", "I want to sleep", "please open the window", "turn on the light",
        "I am hungry", "I am tired", "how are you today", "good morning", "yes", "no", "thank you", "okay",
    ],
    "val": [
        "I am not hurt", "the doctor is very friendly", "I don't want to go to the hospital",
        "my family lives in the city", "it is not dangerous", "I fell asleep early", "you helped me a lot",
        "my dad called me last night", "I did not fall", "the ambulance passed by our street",
        "I can breathe easily", "please pass the salt", "nothing hurts today", "this is not urgent",
    ],
    "val_2": [
        "I'm not in any pain", "we don't need an ambulance", "my doctor gave me good news",
        "I was in the hospital last year", "my wife is a nurse", "that was very helpful thank you",
        "my husband will call later", "I'm feeling safe at home", "temperatures will fall tonight",
        "I can breathe normally again", "my son called to say hello", "the emergency is over",
        "my back doesn't hurt now", "no I haven't fallen", "the fire was warm and cozy",
        "I read a book about a doctor", "our family went to the park", "help is not needed",
        "the hospital food was good", "I'm going to call my friend about the game",
        "it's a dangerous sport", "she takes my breath away", "I would like some tea", "what time is it",
        "please close the door", "I'm cold can I have a blanket",
    ],
    "test": [
        "I'm not hurting anymore", "you don't have to call the doctor", "the ambulance has left already",
        "my uncle drives an ambulance", "we visited grandma in the hospital last month", "I don't have any pain",
        "autumn is also called fall", "I'm fine I don't need help", "that joke hurt my feelings",
        "my daughter is a doctor in London", "she helped me carry the bags", "it wasn't dangerous at all",
        "I like breathing fresh air", "the fire alarm test is on Monday", "they fell behind in the game",
        "my family is happy", "our dog is choking up the drain", "can you help me find my glasses",
        "the police drama starts at nine", "I had an emergency meeting at work", "my brother phoned me earlier",
        "that exercise is painful but good", "don't worry I'm safe now", "the baby fell asleep",
        "tell me a story", "I want to go outside", "could I have some soup", "it is raining today",
        "please turn down the volume", "I need to use the toilet", "who is at the door", "I feel happy today",
    ],
}  # fmt: skip

_BODY = [
    "head", "chest", "stomach", "back", "leg", "arm", "knee", "foot", "hand", "throat", "ear", "side", "belly", "heart",
]  # fmt: skip
_FAMILY = [
    "mother", "father", "mom", "dad", "son", "daughter", "wife", "husband", "brother", "sister", "family",
    "aunt", "grandson", "caregiver",
]  # fmt: skip
_TRAIN_FORMS: dict[str, tuple[list[str], list[str]]] = {
    "Pain": (
        [
            "my {} hurts", "my {} hurts so bad", "my {} is hurting a lot", "I have pain in my {}", "there is a pain in my {}",
            "my {} is very painful", "my {} aches", "I have a strong pain in my {}", "ow my {}", "my {} is sore and it hurts",
        ],
        _BODY,
    ),
    "Call Family": (
        [
            "call my {}", "please phone my {}", "can you call my {} for me", "I want my {}", "I need my {} now",
            "tell my {} to come", "get my {} please", "I want to talk to my {}", "contact my {}", "bring my {} here",
            "let me speak to my {}", "my {} should come now", "give my {} a call",
        ],
        _FAMILY,
    ),
    "Fall": (
        [
            "I fell {}", "I have fallen {}", "I slipped {}", "I tripped {}", "I had a fall {}", "I fell and hurt myself {}",
            "I am lying {} and cannot get up", "help I fell {}",
        ],
        ["in the bedroom", "on the stairs", "in the hall", "on the ground", "from the bed", "outside", "near the door"],
    ),
    "Hospital": (
        [
            "take me to {}", "I need to go to {}", "please drive me to {}", "I have to get to {} now", "bring me to {} quickly",
            "I want to go to {} right away", "we must go to {}", "hurry to {}", "can we go to {} now",
        ],
        ["the hospital", "a hospital", "the emergency room", "the clinic"],
    ),
    "Doctor": (
        [
            "I need {}", "get {}", "call {}", "please send {}", "find {} quickly", "I want {}", "I need to see {} now",
            "bring {} here", "can you call {}", "ask {} to come", "I feel very ill get {}", "someone get {}",
        ],
        ["a doctor", "the doctor", "my doctor", "a nurse", "the nurse"],
    ),
    "Ambulance": (
        [
            "call {}", "I need {}", "send {}", "get me {}", "please call {} now", "somebody call {}", "we need {} here",
            "bring {} fast", "can you send {}", "{} please", "{} quick", "I am hurt call {}", "she needs {}",
        ],
        ["an ambulance", "the ambulance", "ambulance"],
    ),
    "Cannot Breathe": (
        [
            "I can't {}", "I cannot {}", "I can not {} well", "I am struggling to {}", "it is difficult to {}", "help I can't {}",
            "I am finding it hard to {}", "I can hardly {}", "suddenly I can't {}",
        ],
        ["breathe", "get air", "catch my breath", "take a breath", "get enough air"],
    ),
    "Danger": (
        [
            "there is {}", "help there is {}", "I can see {}", "I am scared there is {}", "come quick there is {}",
        ],
        [
            "a fire", "smoke", "a thief in the house", "a man with a gun", "someone breaking in", "a gas smell",
            "a stranger outside my window", "danger", "a robber",
        ],
    ),
    "Help": (
        ["{}", "please {}", "{} now", "{} quickly", "hello {}", "{} I am alone"],
        [
            "help me", "somebody help me", "come and help", "I need help", "I need your help", "can somebody help",
            "I need assistance", "give me a hand", "come to me", "help me get up",
        ],
    ),
    "Emergency": (
        ["{}", "please hurry {}", "{} come fast", "help {}", "quick {}"],
        [
            "it is an emergency", "this is an emergency", "emergency", "it is very urgent", "I need urgent help",
            "it is a medical emergency", "call the emergency number", "call 911", "this is serious", "it is critical",
        ],
    ),
}  # fmt: skip
_MORE_TRAIN: dict[str, list[str]] = {
    "Danger": [
        "the curtains are burning", "the oven is on fire", "I am in danger", "I am afraid of this man", "he is hitting me",
        "someone is hurting me", "he has a weapon", "please help it is not safe here", "I hear someone in the house",
        "get out there is a fire", "send the police", "I need the police", "they are threatening us", "something is on fire",
    ],
    "Cannot Breathe": [
        "I am suffocating", "food is stuck in my throat", "I am choking on food", "my throat is closing", "my breathing is getting worse",
        "I am out of breath", "I need oxygen", "I am having an asthma attack", "my chest is tight and I can't breathe",
        "I am wheezing", "breathing hurts", "I feel breathless",
    ],
    "Pain": [
        "ouch", "ouch that hurts", "I am in agony", "it hurts everywhere", "I feel awful pain", "the pain does not stop",
        "please stop the pain", "I need my pain medicine it hurts", "I have a stabbing pain", "I have a burning pain",
        "it is hurting so much", "I am aching all over", "I have terrible cramps",
    ],
    "Fall": [
        "I cannot stand up", "I am on the floor and can't move", "I lost my balance", "I fell out of my wheelchair",
        "I fell and hit my head", "I collapsed", "I just had a fall", "I am stuck on the floor",
    ],
    "Help": [
        "I am stuck please help", "don't leave me alone", "is anyone there", "can anybody hear me", "I need somebody",
        "please come here", "I can't do it help me", "assist me",
    ],
}  # fmt: skip


def training_sentences(label: str) -> list[str]:
    """All training wordings of one emergency class."""
    forms, words = _TRAIN_FORMS[label]
    out = [*EMERGENCY_PHRASES[label], *TRAIN[label], *_MORE_TRAIN.get(label, [])]
    return out + [f.format(w) for f in forms for w in words]


_THINGS = ["help", "a doctor", "an ambulance", "the hospital", "my family", "a nurse"]
_STATES = ["in pain", "hurt", "in danger", "choking", "injured", "bleeding"]
_EVENTS = [
    "I fell", "my chest hurt", "I was in pain", "I couldn't breathe", "there was a fire",
    "I called an ambulance", "I went to the hospital", "I saw the doctor", "I needed help",
]  # fmt: skip


def denials_and_past_events() -> list[str]:
    """More training sentences where the emergency words do not mean an emergency."""
    out = [
        f.format(x)
        for f in ("I don't need {}", "no need for {}", "I didn't ask for {}")
        for x in _THINGS
    ]
    out += [
        f.format(x)
        for f in ("I am not {}", "she is not {} anymore", "nobody is {}")
        for x in _STATES
    ]
    out += [
        f"{x} {when}"
        for x in _EVENTS
        for when in ("a long time ago", "when I was a child", "but I am fine now")
    ]
    return out


# CLINC150 has requests that are real "Call Family" or medical alerts here.
_AMBIGUOUS = re.compile(
    r"\b(call|phone|dial|ring|contact)\b.*\b(mom|mother|mum|dad|father|son|daughter|"
    r"wife|husband|brother|sister|family|parents|home|doctor|police|911|ambulance)\b"
)


def normalise(text: str) -> str:
    """Lower case, words only: Whisper's capitals and punctuation carry no meaning here."""
    text = text.lower().replace("\u2019", "'")
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", text).split())


def load_clinc(path: Path = PATHS.intent_clinc_path) -> dict[str, list[str]]:
    """Ordinary sentences per split, downloaded on first use."""
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(CLINC_URL, timeout=60) as response:
            path.write_bytes(response.read())
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for split in ("train", "val", "test"):
        rows = raw[split] + raw[f"oos_{split}"]
        texts = [normalise(t) for t, intent in rows if intent != "make_call"]
        out[split] = [t for t in texts if t and not _AMBIGUOUS.search(t)]
    return out


# Words that can be a call for help when said alone, so never used as "none".
_ALARM_WORD = re.compile(
    r"help\w*|assist\w*|emergenc\w*|urgent\w*|critical|serious|pain\w*|ouch|ow|hurt\w*|ach\w+|"
    r"sore|agony|cramps?|fall\w*|fell|slip\w*|trip\w*|collaps\w*|stuck|doctors?|physician|"
    r"nurses?|medic\w*|sick|ill|ambulances?|hospitals?|clinic|er|911|danger\w*|fire|burn\w*|"
    r"smoke|gas|police|gun|knife|thief|robber|attack\w*|unsafe|breath\w*|chok\w*|suffocat\w*|"
    r"air|oxygen|inhaler|asthma|wheez\w*|call|phone|family|mother|mom|mum|father|dad|son|"
    r"daughter|wife|husband|brother|sister|parents|caregiver|come|please|hurry"
)


def short_utterances(sentences: list[str], n: int, seed: int) -> list[str]:
    """Ordinary single words and 2-3 word fragments cut from ordinary sentences.

    People also say single words, and Whisper turns unclear speech into odd ones.
    Without these the model has only seen full sentences as "none".
    """
    rng = random.Random(seed)
    words = sorted({w for s in sentences for w in s.split() if len(w) > 1})
    words = [w for w in words if not _ALARM_WORD.fullmatch(w)]
    out = rng.sample(words, min(n, len(words)))
    for sentence in rng.sample(sentences, min(n, len(sentences))):
        parts = sentence.split()
        size = rng.choice((2, 3))
        start = rng.randrange(max(1, len(parts) - size + 1))
        part = parts[start : start + size]
        if not any(_ALARM_WORD.fullmatch(w) for w in part):
            out.append(" ".join(part))
    return out


def build_text_dataset(clinc: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Columns: text, label, split, source ("written", "hard", "clinc" or "short")."""
    clinc = clinc if clinc is not None else load_clinc()
    written = {
        "train": {c: training_sentences(c) for c in TRAIN},
        "val": {c: VAL[c] + VAL_2[c] for c in VAL},
        "test": TEST,
    }
    hard = {
        "train": HARD_NONE["train"] + denials_and_past_events(),
        "val": HARD_NONE["val"] + HARD_NONE["val_2"],
        "test": HARD_NONE["test"],
    }
    rows = []
    # Test first: when a sentence repeats, the first copy is kept, so nothing that is
    # tested can be in training.
    for split in ("test", "val", "train"):
        for label, texts in written[split].items():
            rows += [(t, label, split, "written") for t in texts]
        rows += [(t, "none", split, "hard") for t in hard[split]]
        rows += [(t, "none", split, "clinc") for t in clinc[split]]
        short = short_utterances(clinc[split], 2000 if split == "train" else 500, 0)
        rows += [(t, "none", split, "short") for t in short]
    df = pd.DataFrame(rows, columns=["text", "label", "split", "source"])
    df["text"] = df["text"].map(normalise)
    return df.drop_duplicates("text").reset_index(drop=True)
