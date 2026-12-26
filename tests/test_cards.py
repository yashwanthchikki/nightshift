import json

import pytest

from nightshift.cards import Card, CardError, CardStore


@pytest.fixture
def store(tmp_path):
    CardStore.create(tmp_path / "image", [Card("a", "Say hello."), Card("b", "Say bye.")])
    return CardStore(tmp_path / "image", tmp_path / "volume")


def test_starts_with_the_original_words(store):
    ref = store.originals["a"].reference
    used = set()
    assert store.fill({"m": [f"x {ref} y", 3, None]}, used) == {"m": ["x Say hello. y", 3, None]}
    assert used == {"a"}


def test_save_switch_and_go_back(store):
    v = store.save("a", "Say hello warmly.")
    assert v == 1 and store.text("a") == "Say hello."  # saved is not the same as in use
    store.activate("a", 1)
    assert store.text("a") == "Say hello warmly." and store.text("b") == "Say bye."
    store.activate("a", 0)
    assert store.text("a") == "Say hello."
    with pytest.raises(CardError):
        store.activate("a", 9)


def test_new_container_keeps_the_lesson_but_a_new_prompt_does_not(store, tmp_path):
    store.activate("a", store.save("a", "learned"))
    assert CardStore(tmp_path / "image", tmp_path / "volume").text("a") == "learned"
    CardStore.create(tmp_path / "image2", [Card("a", "Say hello in Hindi."), Card("b", "Say bye.")])
    assert CardStore(tmp_path / "image2", tmp_path / "volume").text("a") == "Say hello in Hindi."
    assert CardStore(tmp_path / "image", tmp_path / "volume").text("a") == "learned"  # and back again


def test_damaged_version_falls_back(store):
    store.activate("a", store.save("a", "learned"))
    next((store.volume / "cards/a").rglob("v0001.json")).write_text("{")
    assert store.text("a") == "Say hello."


def test_frozen_or_no_volume(store, tmp_path, monkeypatch):
    with pytest.raises(CardError):
        CardStore(tmp_path / "image").save("a", "x")
    store.activate("a", store.save("a", "learned"))
    monkeypatch.setenv("NIGHTSHIFT_FROZEN", "1")
    assert store.text("a") == "learned"
    with pytest.raises(CardError):
        store.activate("a", 0)


@pytest.mark.parametrize("ref", ["[[nightshift:nope:00000000]]", "[[nightshift:a:00000000]]"])
def test_unknown_or_outdated_reference_is_an_error(store, ref):
    with pytest.raises(CardError):
        store.fill(ref)
