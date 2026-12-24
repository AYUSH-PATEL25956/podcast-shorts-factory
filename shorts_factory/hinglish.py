"""Conversational Devanagari -> Roman Hinglish transliterator (zero external dependencies).

Designed for podcast Shorts/Reels captions:
- Keeps already-Latin English words untouched ("AI", "startup", "bro").
- Converts Devanagari words word-by-word so Whisper timestamps stay 100% locked.
- Uses a conversational podcast word table + schwa-deletion fallback so output reads
  like natural creator Hinglish ("aaj hum baat karenge"), not academic IAST.
"""

from __future__ import annotations

import re
from typing import Dict, List

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# High-frequency spoken Hindi podcast words mapped to natural creator Hinglish.
COMMON_HINGLISH: Dict[str, str] = {
    "मैं": "main",
    "में": "mein",
    "मेरा": "mera",
    "मेरी": "meri",
    "मेरे": "mere",
    "मुझे": "mujhe",
    "मुझको": "mujhko",
    "हम": "hum",
    "हमारा": "humara",
    "हमारी": "humari",
    "हमारे": "humare",
    "हमें": "humein",
    "तुम": "tum",
    "तुम्हारा": "tumhara",
    "तुम्हारी": "tumhari",
    "तुम्हारे": "tumhare",
    "तुम्हें": "tumhein",
    "आप": "aap",
    "आपका": "aapka",
    "आपकी": "aapki",
    "आपके": "aapke",
    "आपको": "aapko",
    "यह": "yeh",
    "ये": "ye",
    "वह": "woh",
    "वो": "wo",
    "इस": "is",
    "उस": "us",
    "इन": "in",
    "उन": "un",
    "यहाँ": "yahan",
    "यहां": "yahan",
    "वहाँ": "wahan",
    "वहां": "wahan",
    "कहाँ": "kahan",
    "कहां": "kahan",
    "जहाँ": "jahan",
    "जहां": "jahan",
    "है": "hai",
    "हैं": "hain",
    "हूँ": "hoon",
    "हूं": "hoon",
    "था": "tha",
    "थी": "thi",
    "थे": "the",
    "हो": "ho",
    "होता": "hota",
    "होती": "hoti",
    "होते": "hote",
    "होगा": "hoga",
    "होगी": "hogi",
    "होंगे": "honge",
    "हुआ": "hua",
    "हुई": "hui",
    "हुए": "hue",
    "नहीं": "nahi",
    "नही": "nahi",
    "मत": "mat",
    "क्या": "kya",
    "क्यों": "kyon",
    "क्यूं": "kyun",
    "कब": "kab",
    "कैसे": "kaise",
    "कैसा": "kaisa",
    "कैसी": "kaisi",
    "कौन": "kaun",
    "किस": "kis",
    "किसी": "kisi",
    "कुछ": "kuch",
    "सब": "sab",
    "सभी": "sabhi",
    "बहुत": "bahut",
    "ज्यादा": "zyada",
    "ज़्यादा": "zyada",
    "कम": "kam",
    "थोड़ा": "thoda",
    "थोड़ी": "thodi",
    "थोड़े": "thode",
    "बड़ा": "bada",
    "बड़ी": "badi",
    "बड़े": "bade",
    "छोटा": "chhota",
    "छोटी": "chhoti",
    "छोटे": "chhote",
    "अच्छा": "accha",
    "अच्छी": "acchi",
    "अच्छे": "acche",
    "बुरा": "bura",
    "सही": "sahi",
    "गलत": "galat",
    "सच": "sach",
    "झूठ": "jhooth",
    "और": "aur",
    "या": "ya",
    "पर": "par",
    "लेकिन": "lekin",
    "मगर": "magar",
    "क्योंकि": "kyunki",
    "अगर": "agar",
    "तो": "toh",
    "भी": "bhi",
    "ही": "hi",
    "बस": "bas",
    "सिर्फ": "sirf",
    "सिर्फ़": "sirf",
    "अभी": "abhi",
    "अब": "ab",
    "फिर": "phir",
    "पहले": "pehle",
    "बाद": "baad",
    "आज": "aaj",
    "कल": "kal",
    "जब": "jab",
    "तब": "tab",
    "तक": "tak",
    "से": "se",
    "को": "ko",
    "का": "ka",
    "की": "ki",
    "के": "ke",
    "ने": "ne",
    "पे": "pe",
    "साथ": "saath",
    "लिए": "liye",
    "बारे": "baare",
    "बात": "baat",
    "चीज़": "cheez",
    "चीज": "cheez",
    "चीजें": "cheezein",
    "लोग": "log",
    "लोगों": "logon",
    "पैसा": "paisa",
    "पैसे": "paise",
    "समय": "samay",
    "वक्त": "waqt",
    "ज़िंदगी": "zindagi",
    "जिंदगी": "zindagi",
    "जिन्दगी": "zindagi",
    "काम": "kaam",
    "दुनिया": "duniya",
    "सोच": "soch",
    "दिमाग": "dimaag",
    "दिल": "dil",
    "तरीका": "tareeka",
    "वजह": "wajah",
    "मतलब": "matlab",
    "शुरू": "shuru",
    "खत्म": "khatam",
    "कर": "kar",
    "करना": "karna",
    "करने": "karne",
    "करता": "karta",
    "करती": "karti",
    "करते": "karte",
    "करो": "karo",
    "करेंगे": "karenge",
    "किया": "kiya",
    "दिया": "diya",
    "लिया": "liya",
    "गया": "gaya",
    "गई": "gayi",
    "गए": "gaye",
    "रहा": "raha",
    "रही": "rahi",
    "रहे": "rahe",
    "सकता": "sakta",
    "सकती": "sakti",
    "सकते": "sakte",
    "चाहिए": "chahiye",
    "पता": "pata",
    "लगता": "lagta",
    "लगती": "lagti",
    "लगते": "lagte",
    "समझ": "samajh",
    "बताओ": "batao",
    "देखो": "dekho",
    "सुनो": "suno",
    "सोचो": "socho",
    "जाओ": "jao",
    "आओ": "aao",
    "एक": "ek",
    "दो": "do",
    "तीन": "teen",
    "सौ": "sau",
    "हज़ार": "hazaar",
    "हजार": "hazaar",
    "लाख": "laakh",
    "करोड़": "crore",
    "भाई": "bhai",
    "दोस्त": "dost",
    "यार": "yaar",
    "बिल्कुल": "bilkul",
    "शायद": "shayad",
    "जरूर": "zaroor",
    "ज़रूर": "zaroor",
    "एकदम": "ekdum",
    "आखिर": "aakhir",
    "सवाल": "sawaal",
    "जवाब": "jawaab",
    "कहानी": "kahani",
    "गलती": "galti",
    "सफलता": "safalta",
    "मेहनत": "mehnat",
    "सपना": "sapna",
    "सपने": "sapne",
    "भरोसा": "bharosa",
    "खुद": "khud",
    "ख़ुद": "khud",
    "अपना": "apna",
    "अपनी": "apni",
    "अपने": "apne",
    "दूसरा": "doosra",
    "दूसरी": "doosri",
    "दूसरे": "doosre",
    "पहला": "pehla",
    "पहली": "pehli",
}

_CONSONANTS: Dict[str, str] = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    # Nukta precomposed letters
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f", "य़": "y",
}

_NUKTA_MAP: Dict[str, str] = {
    "क": "q", "ख": "kh", "ग": "gh", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f", "य": "y",
}

_INDEP_VOWELS: Dict[str, str] = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ॲ": "ae",
}

_MATRAS: Dict[str, str] = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "ae",
}

_VIRAMA = "्"
_NUKTA = "़"
_ANUSVARA = "ं"
_CHANDRABINDU = "ँ"
_VISARGA = "ः"
_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def has_devanagari(text: str) -> bool:
    """Return True if text contains any Devanagari character."""
    return bool(_DEVANAGARI_RE.search(text or ""))


def _transliterate_devanagari_word(word: str) -> str:
    """Transliterate one pure Devanagari token to conversational Roman Hinglish."""
    if word in COMMON_HINGLISH:
        return COMMON_HINGLISH[word]

    # Build phonetic syllable units: list of (roman_str, has_inherent_a, is_consonant)
    units: List[List] = []
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        if ch in _INDEP_VOWELS:
            units.append([_INDEP_VOWELS[ch], False, False])
            i += 1
            continue

        if ch in _CONSONANTS:
            cons = _CONSONANTS[ch]
            i += 1
            # Combine trailing nukta (e.g. ज + ़ -> z)
            if i < n and word[i] == _NUKTA:
                cons = _NUKTA_MAP.get(ch, cons)
                i += 1
            if i < n and word[i] == _VIRAMA:
                units.append([cons, False, True])
                i += 1
            elif i < n and word[i] in _MATRAS:
                matra = _MATRAS[word[i]]
                units.append([cons + matra, False, False])
                i += 1
            else:
                units.append([cons, True, True])
            continue

        if ch in (_ANUSVARA, _CHANDRABINDU):
            # Look ahead: labial consonant -> 'm', else 'n'
            nxt = word[i + 1] if i + 1 < n else ""
            nasal = "m" if nxt in {"प", "फ", "ब", "भ", "म"} else "n"
            if units and units[-1][1]:
                units[-1][0] += "a"
                units[-1][1] = False
            units.append([nasal, False, True])
            i += 1
            continue

        if ch == _VISARGA:
            units.append(["h", False, False])
            i += 1
            continue

        if ch == "।":
            units.append([".", False, False])
            i += 1
            continue

        if ch == "॥":
            units.append([".", False, False])
            i += 1
            continue

        units.append([ch.translate(_DIGITS), False, False])
        i += 1

    # Apply natural Hindi schwa deletion:
    # 1. Word-final inherent 'a' is dropped (e.g. नाम -> naam, घर -> ghar).
    # 2. Internal inherent 'a' between two consonants followed by a voweled syllable is often dropped (e.g. कमरा -> kamra).
    total = len(units)
    out: List[str] = []
    for idx, (text_part, has_inherent, _is_cons) in enumerate(units):
        out.append(text_part)
        if not has_inherent:
            continue
        if idx == total - 1 and total > 1:
            continue
        # Drop medial schwa if preceded by a vowel-bearing unit and followed by a CV unit
        if 0 < idx < total - 1:
            prev_had_vowel = units[idx - 1][1] or (not units[idx - 1][2])
            nxt_is_voweled = (not units[idx + 1][2]) or units[idx + 1][1]
            if prev_had_vowel and nxt_is_voweled and len(text_part) <= 2:
                continue
        out.append("a")

    return "".join(out)


def transliterate_to_hinglish(text: str) -> str:
    """Convert any Devanagari spans in `text` to natural Hinglish while preserving English words & punctuation."""
    if not text or not has_devanagari(text):
        return text

    # Split preserving whitespace and punctuation boundaries
    tokens = re.split(r"(\s+|[^\w\u0900-\u097F]+)", text)
    converted: List[str] = []
    for tok in tokens:
        if not tok:
            continue
        if tok == "।":
            converted.append(".")
        elif tok == "॥":
            converted.append(".")
        elif has_devanagari(tok):
            converted.append(_transliterate_devanagari_word(tok))
        else:
            converted.append(tok)
    return "".join(converted)
