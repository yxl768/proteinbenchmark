"""Baselines consume only model-visible prompt payloads, never evaluator labels."""
from __future__ import annotations

import math

from .prompts import parse_payload


def change_label(a, b):
    return {(True, True): "retained", (False, False): "absent",
            (False, True): "gained", (True, False): "lost"}[(a, b)]


def single_measurement(payload, coordinate_key="coordinates"):
    atoms = payload["query_atoms"]
    fact = payload.get("distance_fact")
    if fact and set(fact["atom_pair"]) == set(atoms):
        return fact["distance_angstrom"]
    coordinates = payload.get(coordinate_key, {})
    if not all(atom in coordinates for atom in atoms):
        return None
    a, b = (coordinates[atom] for atom in atoms)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def solve(prompt):
    payload = parse_payload(prompt)
    atoms, cutoff = payload["query_atoms"], payload["contact_cutoff_angstrom"]
    if payload["task"] == "ca_contact":
        distance = single_measurement(payload)
        return {"answer": None if distance is None else ("contact" if distance < cutoff else "no_contact"),
                "evidence": {"atom_pair": atoms, "distance_angstrom": distance},
                "confidence": 0. if distance is None else 1., "abstain": distance is None}
    a = single_measurement(payload, "coordinates_A")
    b = single_measurement(payload, "coordinates_B")
    if a is None or b is None:
        return {"abstain": True, "confidence": 0.}
    ca, cb = a < cutoff, b < cutoff
    return {"answer_A": "contact" if ca else "no_contact", "answer_B": "contact" if cb else "no_contact",
            "change": change_label(ca, cb), "evidence": {"atom_pair": atoms,
            "distance_A_angstrom": a, "distance_B_angstrom": b, "delta_distance_angstrom": b - a},
            "confidence": 1., "abstain": False}


def constant(prompt, contact=False):
    payload = parse_payload(prompt)
    answer = "contact" if contact else "no_contact"
    if payload["task"] == "ca_contact":
        return {"answer": answer, "evidence": {}, "confidence": .5, "abstain": False}
    return {"answer_A": answer, "answer_B": answer, "change": "retained" if contact else "absent",
            "evidence": {}, "confidence": .5, "abstain": False}
