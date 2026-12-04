"""Exact NeMo TalkNet Phonemes/Chars vocabulary, ARPAbet parser (horsewords.clean), and spoken text normalizer."""

from __future__ import annotations

import itertools
import os
import re
import string
import unicodedata
from pathlib import Path
from typing import Any, Optional

_G2P_SINGLETON = None


def _ensure_nltk_resources() -> None:
    """Ensure NLTK resources exist, handling NLTK 3.9+ tagger rename cleanly."""
    import nltk

    needed = [
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("corpora/cmudict", "cmudict"),
    ]
    for path_key, pkg in needed:
        try:
            nltk.data.find(path_key)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass


def get_g2p():
    global _G2P_SINGLETON
    if _G2P_SINGLETON is None:
        _ensure_nltk_resources()
        import g2p_en

        _G2P_SINGLETON = g2p_en.G2p()
    return _G2P_SINGLETON


def normalize_spoken_text(text: str) -> str:
    """Normalize Whisper / written text into spoken English for G2P and CTC alignment."""
    text = text.strip()
    if not text:
        return ""
    # Normalize unicode punctuation
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": ", ",
        "\u2026": "...",
        "&": " and ",
        "%": " percent",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)

    # Expand common abbreviations
    abbrevs = [
        (r"\bMr\.", "Mister"),
        (r"\bMrs\.", "Missus"),
        (r"\bMs\.", "Miss"),
        (r"\bDr\.", "Doctor"),
        (r"\bSt\.", "Saint"),
        (r"\bProf\.", "Professor"),
        (r"\betc\.", "etcetera"),
    ]
    for pat, rep in abbrevs:
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)

    # Expand currency and numbers using inflect if present
    try:
        import inflect

        p = inflect.engine()

        def _dollars(m: re.Match) -> str:
            amt = m.group(1).replace(",", "")
            if "." in amt:
                d, c = amt.split(".", 1)
                d_w = p.number_to_words(int(d)) if d else "zero"
                c_int = int(c[:2].ljust(2, "0"))
                return f"{d_w} dollars and {p.number_to_words(c_int)} cents" if c_int else f"{d_w} dollars"
            return f"{p.number_to_words(int(amt))} dollars"

        text = re.sub(r"\$(\d[\d,]*(?:\.\d+)?)", _dollars, text)

        def _num(m: re.Match) -> str:
            raw = m.group(0).replace(",", "")
            try:
                if "." in raw:
                    return p.number_to_words(raw)
                val = int(raw)
                if 1900 <= val <= 2099:
                    return p.number_to_words(val, group=2)
                return p.number_to_words(val)
            except Exception:
                return raw

        # Do not touch ARPAbet stress digits inside {...}
        parts = re.split(r"(\{[^}]*\})", text)
        for i in range(0, len(parts), 2):
            parts[i] = re.sub(r"\b\d[\d,]*(?:\.\d+)?\b", _num, parts[i])
        text = "".join(parts)
    except Exception:
        pass

    text = re.sub(r"\s+", " ", text).strip()
    return text


class BaseVocab:
    PUNCT = (
        ",", ".", "!", "?", "-",
        ":", ";", "/", '"', "(",
        ")", "[", "]", "{", "}",
    )
    PAD, BLANK, OOV = "<pad>", "<blank>", "<oov>"

    def __init__(
        self,
        labels: list[str],
        *,
        pad: str = PAD,
        blank: str = BLANK,
        oov: str = OOV,
        sep: str = "",
        add_blank_at: Optional[str] = "last_but_one",
    ):
        labels = list(labels)
        self.pad, labels = len(labels), labels + [pad]

        if add_blank_at is not None:
            self.blank, labels = len(labels), labels + [blank]
        else:
            self.blank = -1

        self.oov, labels = len(labels), labels + [oov]

        if add_blank_at == "last":
            labels[-1], labels[-2] = labels[-2], labels[-1]
            self.oov, self.blank = self.blank, self.oov

        self.labels = labels
        self.sep = sep
        self._util_ids = {self.pad, self.blank, self.oov}
        self._label2id = {l: i for i, l in enumerate(labels)}
        self._id2label = labels

    def __call__(self, text: str) -> list[int]:
        return self.encode(text)

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, tokens: list[int]) -> str:
        return self.sep.join(self._id2label[t] for t in tokens if t not in self._util_ids)


class PhonemesVocab(BaseVocab):
    """Exact NeMo `vocabs.Phonemes` (matches `qn5x5_libri_tts_phonemes` and all TalkNet `.nemo` files)."""

    VOWELS = (
        "AA", "AE", "AH", "AO", "AW",
        "AY", "EH", "ER", "EY", "IH",
        "IY", "OW", "OY", "UH", "UW",
    )
    CONSONANTS = (
        "B", "CH", "D", "DH", "F", "G",
        "HH", "JH", "K", "L", "M", "N",
        "NG", "P", "R", "S", "SH", "T",
        "TH", "V", "W", "Y", "Z", "ZH",
    )

    def __init__(
        self,
        punct: bool = True,
        stresses: bool = False,
        spaces: bool = True,
        chars: bool = False,
        *,
        space: str = " ",
        silence: Optional[str] = None,
        apostrophe: bool = True,
        oov: str = BaseVocab.OOV,
        sep: str = "|",
        add_blank_at: Optional[str] = "last",
        pad_with_space: bool = False,
        **_ignored: Any,
    ):
        labels: list[str] = []
        self.space, labels = len(labels), labels + [space]
        if silence is not None:
            self.silence, labels = len(labels), labels + [silence]

        labels.extend(self.CONSONANTS)
        vowels = list(self.VOWELS)
        if stresses:
            vowels = [f"{p}{s}" for p, s in itertools.product(vowels, (0, 1, 2))]
        labels.extend(vowels)

        if chars:
            labels.extend(string.ascii_lowercase)
        if apostrophe:
            labels.append("'")
        if punct:
            labels.extend(self.PUNCT)

        super().__init__(labels, oov=oov, sep=sep, add_blank_at=add_blank_at)
        self.punct = punct
        self.stresses = stresses
        self.spaces = spaces
        self.pad_with_space = pad_with_space

    def encode(self, text: str) -> list[int]:
        ps: list[str] = []
        space = self.labels[self.space]
        labels_set = set(self.labels)
        g2p = get_g2p()

        for p in g2p(text):
            if p.isalnum() and len(p) == 3 and not self.stresses:
                p = p[:2]
            if p == space and len(ps) > 0 and ps[-1] != space:
                ps.append(p)
            if (p.isalnum() or p == "'") and p in labels_set:
                ps.append(p)
            if (p in self.PUNCT) and self.punct:
                if not self.spaces and len(ps) > 0 and ps[-1] == space:
                    ps.pop()
                ps.append(p)

        while ps and ps[-1] == space:
            ps.pop()

        if self.pad_with_space and ps:
            ps = [space] + ps + [space]

        return [self._label2id[p] for p in ps]


class CharsVocab(BaseVocab):
    def __init__(
        self,
        punct: bool = True,
        spaces: bool = False,
        apostrophe: bool = True,
        add_blank_at: Optional[str] = "last_but_one",
        **_ignored: Any,
    ):
        labels: list[str] = []
        self.space, labels = len(labels), labels + [" "]
        labels.extend(string.ascii_lowercase)
        if apostrophe:
            labels.append("'")
        if punct:
            labels.extend(self.PUNCT)
        super().__init__(labels, add_blank_at=add_blank_at)
        self.punct = punct
        self.spaces = spaces

    def encode(self, text: str) -> list[int]:
        text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
        text = text.lower()
        if self.spaces:
            for p in set(text) & set(self.PUNCT):
                text = text.replace(p, f" {p} ")
            text = re.sub(r"\s+", " ", text).strip()
        return [self._label2id[c] for c in text if c in self._label2id]


def make_vocab(
    notation: str = "phonemes",
    punct: bool = True,
    spaces: bool = True,
    stresses: bool = False,
    chars: bool = False,
    add_blank_at: Optional[str] = "last",
    pad_with_space: bool = False,
    **kwargs: Any,
) -> BaseVocab:
    if notation == "chars":
        return CharsVocab(punct=punct, spaces=spaces, add_blank_at=add_blank_at)
    if notation == "phonemes":
        return PhonemesVocab(
            punct=punct,
            stresses=stresses,
            spaces=spaces,
            chars=chars,
            add_blank_at=add_blank_at,
            pad_with_space=pad_with_space,
            **kwargs,
        )
    raise ValueError(f"Unsupported vocab notation: {notation}")


BUILTIN_PRONUNCIATION_FIXES: dict[str, str] = {
    # Fix CMUdict defaults where "-day" / "-ay" words are mapped to "IY" ("ee") instead of "EY"
    "MONDAY": "M AH1 N D EY2",
    "MONDAYS": "M AH1 N D EY2 Z",
    "TUESDAY": "T UW1 Z D EY2",
    "TUESDAYS": "T UW1 Z D EY2 Z",
    "WEDNESDAY": "W EH1 N Z D EY2",
    "WEDNESDAYS": "W EH1 N Z D EY2 Z",
    "FRIDAY": "F R AY1 D EY2",
    "FRIDAYS": "F R AY1 D EY2 Z",
    "SATURDAY": "S AE1 T ER0 D EY2",
    "SATURDAYS": "S AE1 T ER0 D EY2 Z",
    "ASSAY": "AE0 S EY1",
    "BARCLAYS": "B AA1 R K L EY0 Z",
}


class ArpabetTextParser:
    """Exact ControllableTalkNet text -> token_ids + ARPAbet preview, plus dictionary & OOV tooling."""

    def __init__(self, dict_path: str | Path, vocab: Optional[PhonemesVocab] = None):
        self.dict_path = Path(dict_path)
        self.vocab = vocab or make_vocab(
            notation="phonemes", punct=True, spaces=True, stresses=False, add_blank_at="last"
        )
        self.arpadict: dict[str, str] = self._load_dictionary(self.dict_path)
        self._cmudict_words: Optional[set[str]] = None

    @staticmethod
    def _load_dictionary(dict_path: Path) -> dict[str, str]:
        arpadict: dict[str, str] = {}
        if not dict_path.exists():
            return arpadict
        with open(dict_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line.strip() or "  " not in line:
                    continue
                word = line.split("  ", 1)
                arpadict[word[0].strip().upper()] = word[1].strip()
        return arpadict

    def add_dictionary_word(self, word: str, phonemes: str, persist: bool = True) -> None:
        w = word.strip().upper()
        ph = re.sub(r"\s+", " ", phonemes.strip().upper())
        if not w or not ph:
            raise ValueError("Word and phonemes cannot be empty")
        self.arpadict[w] = ph
        if persist and self.dict_path:
            lines = [f"{k}  {v}\n" for k, v in sorted(self.arpadict.items())]
            self.dict_path.write_text("".join(lines), encoding="utf-8")

    def _get_cmudict_words(self) -> set[str]:
        if self._cmudict_words is None:
            _ensure_nltk_resources()
            try:
                from nltk.corpus import cmudict

                self._cmudict_words = {k.upper() for k in cmudict.dict().keys()}
            except Exception:
                self._cmudict_words = set()
        return self._cmudict_words

    def find_oov_words(self, text: str) -> list[str]:
        """Return words not in horsewords.clean, builtin fixes, or CMUdict (for Train tab pronunciation review)."""
        cmu_words = self._get_cmudict_words()
        # Strip inline {ARPABET}
        clean = re.sub(r"\{[^}]*\}", " ", text)
        words = re.findall(r"[A-Za-z][A-Za-z'-]*", clean)
        oov: list[str] = []
        seen: set[str] = set()
        for w in words:
            wu = w.upper()
            if wu in seen:
                continue
            seen.add(wu)
            if (
                wu not in self.arpadict
                and wu not in BUILTIN_PRONUNCIATION_FIXES
                and wu not in cmu_words
                and self._normalize_stretched_oov(wu) is None
            ):
                oov.append(w)
        return oov

    def _normalize_stretched_oov(self, word_upper: str) -> Optional[str]:
        """Recover base word when singing lyrics stretch letters (e.g. sayyy -> SAY, staaay -> STAY, feeeel -> FEEL)."""
        if not word_upper.isalpha() or len(word_upper) < 3:
            return None
        cmu_words = self._get_cmudict_words()
        if word_upper in self.arpadict or word_upper in BUILTIN_PRONUNCIATION_FIXES or word_upper in cmu_words:
            return None

        c_tri = re.sub(r"([A-Z])\1{2,}", r"\1\1", word_upper)
        c_tri1 = re.sub(r"([A-Z])\1{2,}", r"\1", word_upper)
        c_trail = re.sub(r"([A-Z])\1+$", r"\1", word_upper)
        c_all = re.sub(r"([A-Z])\1+", r"\1", word_upper)
        c_mix = re.sub(r"([A-Z])\1+$", r"\1", c_tri1)

        candidates: list[str] = []
        for cand in (c_tri, c_tri1, c_trail, c_all, c_mix):
            if cand != word_upper and cand not in candidates:
                candidates.append(cand)

        for cand in candidates:
            if cand in self.arpadict or cand in BUILTIN_PRONUNCIATION_FIXES or cand in cmu_words:
                return cand
        return None

    def _replace_words(self, text: str) -> str:
        # Preserve existing inline {ARPABET} blocks verbatim
        parts = re.split(r"(\{[^}]*\})", text)
        out: list[str] = []
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                out.append(part)
                continue
            tokens = re.findall(r"[\w'-]+|[^\w'-]", part)
            for i, tok in enumerate(tokens):
                wu = tok.upper()
                if wu in self.arpadict:
                    tokens[i] = "{" + self.arpadict[wu] + "}"
                elif wu in BUILTIN_PRONUNCIATION_FIXES:
                    tokens[i] = "{" + BUILTIN_PRONUNCIATION_FIXES[wu] + "}"
                else:
                    base = self._normalize_stretched_oov(wu)
                    if base:
                        if base in self.arpadict:
                            tokens[i] = "{" + self.arpadict[base] + "}"
                        elif base in BUILTIN_PRONUNCIATION_FIXES:
                            tokens[i] = "{" + BUILTIN_PRONUNCIATION_FIXES[base] + "}"
                        else:
                            tokens[i] = base.lower()
            out.append("".join(tokens))
        return "".join(out)

    def encode(self, text: str) -> tuple[list[int], str]:
        """Exact match to original ExtractDuration._arpa_parse + _to_arpa."""
        z: list[int] = []
        space = self.vocab.labels.index(" ")
        text_in = self._replace_words(text)
        text_in = text_in.replace("\n", " \n").replace(".", ". ")

        while "{" in text_in:
            if "}" not in text_in:
                text_in = text_in.replace("{", "")
            else:
                pre = text_in[: text_in.find("{")]
                if pre.strip() != "":
                    z.extend(self.vocab.encode(pre.strip()))
                z.append(space)

                arpaword = text_in[text_in.find("{") + 1 : text_in.find("}")]
                arpaword_list = (
                    arpaword.replace("0", "").replace("1", "").replace("2", "").strip().split(" ")
                )
                for ph in arpaword_list:
                    if not ph:
                        continue
                    mapped = ph.replace("_", " ")
                    if mapped in self.vocab.labels:
                        z.append(self.vocab.labels.index(mapped))
                z.append(space)
                text_in = text_in[text_in.find("}") + 1 :]

        if text_in.strip() != "":
            z.extend(self.vocab.encode(text_in.strip()))

        while z and z[-1] == space:
            z.pop()
        while z and z[0] == space:
            z.pop(0)

        dedup = [z[i] for i in range(len(z)) if (i == 0) or (z[i] != z[i - 1]) or (z[i] != space)]
        return dedup, self.to_arpa(dedup)

    def to_arpa(self, token_ids: list[int]) -> str:
        arpa = ""
        groups: list[list[int]] = []
        space = self.vocab.labels.index(" ")
        rem = list(token_ids)
        while space in rem:
            idx = rem.index(space)
            groups.append(rem[:idx])
            rem = rem[idx + 1 :]
        groups.append(rem)

        for g in groups:
            if not g:
                continue
            word = " {"
            for s in g:
                lbl = self.vocab.labels[s]
                word += ("_ " if lbl == " " else lbl + " ")
            word += "} "
            if not word.replace("{", "").replace("}", "").replace(" ", "").isalnum():
                word = word.replace("{", "").replace(" }", "")
            arpa += word
        return arpa.replace("  ", " ").replace(" }", "}").strip()
