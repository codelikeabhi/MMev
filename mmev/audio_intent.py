"""Conservative English paraphrases for three specific trained audio classifiers.

An exit has no access to instructions or surrounding context. Accept only a
complete positive question and a bijection onto its entire training vocabulary.
Unrecognized words, qualifications or option descriptions stay on the general path.
"""

import re

from .schema import Choice, Noul

_DIGITS = "Which digit is spoken in the recording?"
_EVENTS = "Which sound is present in the recording?"
_WILDLIFE = "Which animal group is making the main sound in this wildlife recording?"

_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_EVENTS_ALIASES = {
    "chainsaw": ("chain saw", "chainsaw running", "running chainsaw", "chainsaw noise"),
    "clock_tick": ("clock ticking", "ticking clock", "tick of a clock", "clock ticks"),
    "crackling_fire": ("fire crackling", "fire crackle", "crackling flames"),
    "crying_baby": ("baby crying", "baby cry", "crying infant", "infant crying"),
    "dog": ("dog barking", "barking dog", "dog bark", "dog barks"),
    "helicopter": ("helicopter noise", "helicopter flying", "helicopter rotors"),
    "rain": ("rainfall", "falling rain", "rain falling", "raindrops"),
    "rooster": ("rooster crowing", "crowing rooster", "rooster crow", "cock crowing"),
    "sea_waves": ("ocean waves", "waves crashing", "waves on the shore", "ocean surf"),
    "sneezing": ("sneeze", "person sneezing", "someone sneezing", "human sneeze"),
}
_ANIMALS = {
    "Amphibian": ("amphibians", "amphibia", "frogs and toads", "frog or toad"),
    "Bird": ("birds", "aves", "avian", "birdsong", "bird song", "bird singing"),
    "Insect": ("insects", "insecta", "insect chirping", "insects buzzing"),
}

# Require the exact training schema before widening a match. A third-party
# checkpoint with similar option names may define a different task.
_TRAINED = {
    _DIGITS: dict.fromkeys(map(str, range(10))),
    _EVENTS: {k: k.replace("_", " ") for k in _EVENTS_ALIASES},
    _WILDLIFE: dict.fromkeys(_ANIMALS),
}

# Positive templates only. fullmatch prevents an otherwise familiar opening
# from swallowing a negation, second speaker, time range or instruction suffix.
_ASK = r"(?:what|which)"
_PICK = r"(?:identify|select|choose|pick|classify|recognize|name)"
_CLIP = r"(?:this|the) (?:audio |sound |wildlife )?(?:recording|clip|file|sample|audio)"
_WHERE = rf"(?: (?:in|from|on) {_CLIP})?"
_DIGIT = r"(?:(?:single|spoken) )?(?:digit|number|numeral)"
_SOUND = r"(?:(?:main|primary|dominant|environmental) )?(?:sound|noise|sound event)"
_ANIMAL = r"(?:animal(?: group| class| category)?|kind of animal|type of animal|wildlife group)"
_HEARD = r"(?:(?:is|was) (?:present|audible|heard)|can be heard|(?:can|do|did) you hear)"
_PATTERNS = {
    _DIGITS: (
        rf"{_ASK} {_DIGIT} (?:{_HEARD}|(?:is|was) (?:spoken|said|read aloud)){_WHERE}",
        rf"{_ASK} {_DIGIT} (?:does|did) (?:the |this )?(?:speaker|person|voice) say{_WHERE}",
        rf"{_ASK} (?:is|was) the spoken (?:digit|number|numeral){_WHERE}",
        rf"{_PICK} the (?:spoken (?:digit|number|numeral)|(?:digit|number) (?:spoken|said)){_WHERE}",
    ),
    _EVENTS: (
        rf"{_ASK} {_SOUND} {_HEARD}{_WHERE}",
        rf"{_ASK} (?:is|was) the {_SOUND}{_WHERE}",
        rf"{_ASK} (?:of these |of the following )?sounds {_HEARD}{_WHERE}",
        rf"{_PICK} the {_SOUND}{_WHERE}",
        rf"{_PICK} (?:this|the) (?:environmental )?sound",
        rf"{_ASK} {_SOUND} (?:best )?matches {_CLIP}",
    ),
    _WILDLIFE: (
        rf"{_ASK} {_ANIMAL} (?:{_HEARD}|is calling){_WHERE}",
        rf"{_ASK} {_ANIMAL} (?:is making|made|makes|produced|is producing) "
        rf"(?:this|the) (?:(?:main|primary|dominant) )?(?:sound|call|noise){_WHERE}",
        rf"{_PICK} the {_ANIMAL} (?:making|producing) (?:this|the) (?:main )?(?:sound|call){_WHERE}",
        rf"{_PICK} the {_ANIMAL} (?:heard|calling){_WHERE}",
        rf"{_ASK} {_ANIMAL} does (?:this|the) (?:sound|call) (?:belong to|come from)",
    ),
}


def _normalize(text):
    return " ".join(text.casefold().replace("_", " ").split()).rstrip("?.!")


def _aliases():
    result = {_DIGITS: {}, _EVENTS: {}, _WILDLIFE: {}}
    for digit, word in enumerate(_WORDS):
        for name in (str(digit), word, f"{word} ({digit})", f"{digit} ({word})"):
            for prefix in ("", "digit ", "number ", "spoken digit ", "spoken number ", "saying "):
                result[_DIGITS][prefix + name] = str(digit)
    for task, groups in ((_EVENTS, _EVENTS_ALIASES), (_WILDLIFE, _ANIMALS)):
        for key, names in groups.items():
            for name in (_normalize(key), *names):
                result[task][name] = key
            if task == _WILDLIFE:
                for suffix in ("call", "calls", "sound", "sounds", "vocalization"):
                    result[task][f"{key.casefold()} {suffix}"] = key
    return result


_ALIASES = _aliases()


# A one-vs-rest probability is only appropriate for the same single-label
# decision. Presence anywhere in the clip, parity, counting and negation are
# different tasks. A supplied yes/no rubric can also change the meaning.
_BINARY = {
    _DIGITS: (
        r"(?:is|was) the spoken (?:digit|number) (?:the digit )?(.+)",
        r"did the speaker say (?:the digit )?(.+)",
    ),
    _EVENTS: (r"(?:is|was) the (?:main|primary|dominant) sound (?:a |an )?(.+)",),
    _WILDLIFE: (
        r"(?:is|was) the (?:main |primary )?animal group (?:a |an )?(.+)",
        r"(?:is|was) the (?:main|primary) (?:call|sound) from (?:a |an )?(.+)",
    ),
}


def output_indices(trained: Choice, question: Choice | Noul) -> tuple[int, ...] | None:
    """Match a complete permutation, or one positive class for a binary query."""
    task = trained.instructions
    if _TRAINED.get(task) != trained.criteria:
        return None
    instruction = _normalize(question.instructions).removeprefix("please ")
    if isinstance(question, Noul):
        if question.criteria is not None:
            return None
        for pattern in _BINARY[task]:
            if match := re.fullmatch(pattern, instruction):
                key = _ALIASES[task].get(match[1])
                if key is not None:
                    return (list(trained.criteria).index(key),)
        return None
    if len(question.criteria) != len(trained.criteria):
        return None
    if instruction != _normalize(task) and not any(
        re.fullmatch(pattern, instruction) for pattern in _PATTERNS[task]
    ):
        return None

    order = {key: i for i, key in enumerate(trained.criteria)}
    indexes = []
    for key, description in question.criteria.items():
        # A key can be a wire ID (even a digit). Explicit descriptions carry
        # the meaning. Never drop an unknown description to rescue a key.
        value = key if description is None else description
        if len(value) > 128:
            return None
        phrase = _normalize(value).removeprefix("the sound of ")
        phrase = re.sub(r"^(?:a|an|the) ", "", phrase)
        label = _ALIASES[task].get(phrase)
        if label is None:
            return None
        indexes.append(order[label])
    return tuple(indexes) if len(set(indexes)) == len(order) else None
