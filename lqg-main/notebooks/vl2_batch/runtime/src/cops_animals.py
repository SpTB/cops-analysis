"""Shared animal selectors for batch loaders; singular APIs stay singular."""

ALIASES = {"ka": "kaki", "kaki": "kaki", "ly": "lychee", "lychee": "lychee"}


def expand_animals(value):
    """Return canonical animals; None/'both'/'all' selects both monkeys."""
    if value is None or isinstance(value, str) and value.strip().lower() in {"both", "all"}:
        return ("kaki", "lychee")
    values = (value,) if isinstance(value, str) else tuple(value)
    selected = []
    for item in values:
        key = str(item).strip().lower()
        if key not in ALIASES:
            raise ValueError("animal must be ka/kaki, ly/lychee, both, or an animal list")
        animal = ALIASES[key]
        if animal not in selected:
            selected.append(animal)
    if not selected:
        raise ValueError("Select at least one animal")
    return tuple(selected)


def single_animal(value):
    """Normalize one animal; a single-file selector cannot return two files."""
    animals = expand_animals(value)
    if len(animals) != 1:
        raise ValueError("This single-file/day API requires one animal; use a batch loader for animal='both'")
    return animals[0]
