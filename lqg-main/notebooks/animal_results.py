"""Utilities for running analyses independently for one or more animals."""

from collections.abc import Mapping
from cops_animals import expand_animals


def normalize_animals(animals):
    """Return a validated, ordered tuple for one animal or many animals."""
    # Keep this utility's legacy support for arbitrary animal labels, while
    # sharing the CoPs selector shorthand used by all batch loaders.
    if animals is None or (isinstance(animals, str) and animals.strip().lower() in {"both", "all"}):
        return expand_animals(animals)
    if isinstance(animals, str):
        normalized = (animals,)
    else:
        normalized = tuple(animals)
    if not normalized:
        raise ValueError("At least one animal must be selected")
    if any(
        not isinstance(animal, str) or not animal.strip()
        for animal in normalized
    ):
        raise ValueError("Animal names must be non-empty strings")
    if len(set(normalized)) != len(normalized):
        raise ValueError("Animal names must be unique")
    return normalized


def map_animals(animals, function):
    """Evaluate ``function(animal)`` and return results keyed by animal."""
    return {
        animal: function(animal)
        for animal in normalize_animals(animals)
    }


def map_animal_data(data_by_animal, function):
    """Apply a data/model operation independently to each selected animal."""
    if not isinstance(data_by_animal, Mapping):
        raise TypeError("Expected an animal-keyed mapping")
    return {
        animal: function(value)
        for animal, value in data_by_animal.items()
    }


def select_animal(results_by_animal, animal=None):
    """Select one result, requiring a choice only when several are present."""
    if not isinstance(results_by_animal, Mapping):
        return results_by_animal
    if animal is None:
        if len(results_by_animal) != 1:
            raise ValueError(
                "Choose an animal explicitly when multiple results are present"
            )
        return next(iter(results_by_animal.values()))
    if animal not in results_by_animal:
        available = ", ".join(map(str, results_by_animal))
        raise KeyError(
            f"Animal {animal!r} is unavailable; choose from {available}"
        )
    return results_by_animal[animal]

