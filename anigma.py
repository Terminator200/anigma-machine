import os
import pickle
import random

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
ROTOR_FILE = "./rotors_5.pkl"
NUM_AVAILABLE_ROTORS = 5
DEFAULT_ROTOR_ORDER = (1, 2, 3)
DEFAULT_PLUGBOARD_RULES = ["a=m", "t=x", "y=z"]

# When True, pressing Enter on an empty prompt does NOT advance to the next input.
REQUIRE_EXPLICIT_INPUT = True


def prompt_input(message: str, required: bool = REQUIRE_EXPLICIT_INPUT) -> str:
    """Prompt until a non-empty string is entered when required=True."""
    while True:
        value = input(message).strip()
        if value != "" or not required:
            return value
        print("Input cannot be empty. Please enter a value and press Enter.")


def prompt_lowercase_letters(message: str) -> str:
    """Prompt until only lowercase English letters (a-z) with no spaces are entered."""
    while True:
        value = input(message)
        if value == "":
            if REQUIRE_EXPLICIT_INPUT:
                print("Input cannot be empty. Enter lowercase English letters (a-z) only.")
                continue
            return ""
        if all(ch in ALPHABET for ch in value):
            return value
        print("Invalid input: use lowercase English letters (a-z) only, with no spaces or symbols.")


def load_or_create_rotors(path: str = ROTOR_FILE) -> tuple[str, ...]:
    """Load wiring for 5 rotors from disk, or generate and save them if missing."""
    if os.path.exists(path):
        with open(path, "rb") as f:
            loaded = pickle.load(f)
            if isinstance(loaded, (tuple, list)) and len(loaded) >= NUM_AVAILABLE_ROTORS:
                return tuple(loaded[:NUM_AVAILABLE_ROTORS])

    rotors = []
    for _ in range(NUM_AVAILABLE_ROTORS):
        chars = list(ALPHABET)
        random.shuffle(chars)
        rotors.append("".join(chars))

    rotors_tuple = tuple(rotors)
    with open(path, "wb") as f:
        pickle.dump(rotors_tuple, f)

    return rotors_tuple


def parse_rotor_selection(raw: str) -> tuple[int, int, int]:
    """
    Parse 3 selected rotor numbers from 1..5, e.g.:
      - '' -> (1, 2, 3) (only when REQUIRE_EXPLICIT_INPUT is False)
      - '4,1,5' -> (4, 1, 5)
    """
    cleaned = raw.strip()
    if cleaned == "":
        return DEFAULT_ROTOR_ORDER

    parts = [p.strip() for p in cleaned.split(",")]
    if len(parts) != 3:
        raise ValueError("Enter exactly 3 rotor numbers from 1 to 5, e.g. 1,2,3 or 4,1,5")

    selected = []
    for p in parts:
        num = int(p)
        if not (1 <= num <= NUM_AVAILABLE_ROTORS):
            raise ValueError(f"Rotor number must be between 1 and {NUM_AVAILABLE_ROTORS}, got {num}")
        selected.append(num)

    return (selected[0], selected[1], selected[2])


def invert_mapping(mapping: dict[str, str]) -> tuple[dict[str, str], bool]:
    """
    Build inverse mapping for decryption.
    Returns (inverse_map, is_bijection).
    """
    inverse: dict[str, str] = {}
    is_bijection = True

    for src, dst in mapping.items():
        if dst in inverse:
            is_bijection = False
        inverse[dst] = src

    if len(inverse) != len(ALPHABET):
        is_bijection = False

    for ch in ALPHABET:
        inverse.setdefault(ch, ch)

    return inverse, is_bijection


def parse_custom_plugboard(raw: str) -> dict[str, str]:
    """
    Parse custom plugboard mappings and guarantee a valid bijection
    so encryption and decryption always match.
    """
    cleaned = raw.strip().lower()
    if cleaned == "":
        rules = DEFAULT_PLUGBOARD_RULES
    elif cleaned in ("none", "off", "-"):
        return {ch: ch for ch in ALPHABET}
    else:
        rules = [token.strip() for token in cleaned.split(",") if token.strip()]

    mapping = {ch: ch for ch in ALPHABET}

    for rule in rules:
        if "=" in rule:
            parts = [p.strip() for p in rule.split("=")]
            if len(parts) != 2 or not all(p in ALPHABET for p in parts):
                raise ValueError(f"Invalid symmetric rule: '{rule}'")
            a, b = parts
            if a == b:
                raise ValueError(f"Cannot map '{a}' to itself in symmetric rule.")
            for ch in ALPHABET:
                if mapping[ch] in (a, b):
                    mapping[ch] = ch
            mapping[a] = b
            mapping[b] = a
            continue

        if "->" in rule:
            parts = [p.strip() for p in rule.split("->")]
        elif ">" in rule:
            parts = [p.strip() for p in rule.split(">")]
        elif ":" in rule:
            parts = [p.strip() for p in rule.split(":")]
        else:
            raise ValueError(f"Invalid mapping rule: '{rule}' (use e.g. a=m or a>m)")

        if len(parts) != 2:
            raise ValueError(f"Invalid mapping rule: '{rule}'")

        src, dst = parts
        if src not in ALPHABET or dst not in ALPHABET:
            raise ValueError(f"Invalid character in rule: '{rule}'")

        mapping[src] = dst

    _, is_bijection = invert_mapping(mapping)
    if not is_bijection:
        raise ValueError(
            "Plugboard mapping is not one-to-one (bijection); "
            "use a cycle like 'a>m, m>z, z>a' or symmetric pairs like 'a=m, t=x'."
        )

    return mapping


def wiring_to_perms(wiring: str) -> tuple[list[int], list[int]]:
    """Return (forward_perm, inverse_perm) for a 26-letter rotor wiring."""
    fwd = [ALPHABET.index(ch) for ch in wiring]
    inv = [0] * 26
    for i, target in enumerate(fwd):
        inv[target] = i
    return fwd, inv


def reflector_index(idx: int) -> int:
    return 25 - idx


def rotor_pass(idx: int, perm: list[int], offset: int) -> int:
    shifted_in = (idx + offset) % 26
    shifted_out = perm[shifted_in]
    return (shifted_out - offset) % 26


def normalize_offsets_with_carry(p1: int, p2: int, p3: int) -> tuple[int, int, int]:
    """
    Propagate full 26-step revolutions from rotor 1 -> rotor 2 -> rotor 3.
    Example: (27, 0, 5) -> (1, 1, 5).
    """
    carry_2, o1 = divmod(p1, 26)
    carry_3, o2 = divmod(p2 + carry_2, 26)
    _, o3 = divmod(p3 + carry_3, 26)
    return (o1, o2, o3)


def step_rotors(offsets: list[int]) -> list[int]:
    """
    - Rotor 1 steps by 1 on every character.
    - When Rotor 1 completes 26 steps (carry=1), Rotor 2 advances by 1.
    - When Rotor 2 completes 26 steps (carry=1), Rotor 3 advances by 1.
    """
    o1, o2, o3 = offsets
    return list(normalize_offsets_with_carry(o1 + 1, o2, o3))


def enigma_process(
    text: str,
    pool_rotors: tuple[str, ...],
    rotor_selection=(1, 2, 3),
    start_offsets=(0, 0, 0),
    plugboard_map: dict[str, str] | None = None,
    mode: str = "e",
) -> str:
    if any(ch not in ALPHABET for ch in text):
        raise ValueError("Text must contain lowercase English letters (a-z) only, without spaces.")

    selected_wirings = [pool_rotors[i - 1] for i in rotor_selection]
    rotor_perms = [wiring_to_perms(w) for w in selected_wirings]

    offsets = list(normalize_offsets_with_carry(*start_offsets))
    forward_map = plugboard_map or {ch: ch for ch in ALPHABET}
    inverse_map, is_bijection = invert_mapping(forward_map)

    if not is_bijection:
        raise ValueError("Plugboard mapping must be one-to-one for reversible encryption/decryption.")

    pb_map = forward_map if mode == "e" else inverse_map
    result = []

    for ch in text:
        offsets = step_rotors(offsets)

        # 1. Plugboard (entry)
        ch = pb_map[ch]

        # 2. Forward rotor pass
        idx = ALPHABET.index(ch)
        for i in range(3):
            idx = rotor_pass(idx, rotor_perms[i][0], offsets[i])

        # 3. Reflector
        idx = reflector_index(idx)

        # 4. Reverse rotor pass
        for i in range(2, -1, -1):
            idx = rotor_pass(idx, rotor_perms[i][1], offsets[i])

        # 5. Plugboard (exit)
        out_ch = pb_map[ALPHABET[idx]]
        result.append(out_ch)

    return "".join(result)


def parse_offsets(raw: str) -> tuple[int, int, int]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise ValueError("Enter exactly 3 comma-separated numbers, e.g. 0,0,0")
    p1, p2, p3 = (int(p) for p in parts)
    return normalize_offsets_with_carry(p1, p2, p3)


def main():
    pool_rotors = load_or_create_rotors()

    while True:
        mode = prompt_input("Select mode (e = encrypt / d = decrypt / q = quit): ").lower()
        if mode == "q":
            break
        if mode not in ("e", "d"):
            print("Invalid input.")
            continue

        text_prompt = "Enter plain text (a-z only): " if mode == "e" else "Enter cipher text (a-z only): "
        text = prompt_lowercase_letters(text_prompt)

        while True:
            raw_selection = prompt_input("Select 3 rotors from 1-5 (e.g. 1,2,3 or 4,1,5): ")
            try:
                rotor_selection = parse_rotor_selection(raw_selection)
                break
            except ValueError as err:
                print("Error:", err)

        while True:
            raw_offsets = prompt_input("Rotor start positions (e.g. 0,0,0 or 27,0,5): ")
            try:
                start_offsets = (0, 0, 0) if raw_offsets == "" else parse_offsets(raw_offsets)
                print("Normalized start positions:", start_offsets)
                break
            except ValueError as err:
                print("Error:", err)

        while True:
            raw_plugboard = prompt_input(
                "Plugboard rules (e.g. a=m, t=x | cycle a>m,m>z,z>a | 'none'): "
            )
            try:
                plugboard_map = parse_custom_plugboard(raw_plugboard)
                break
            except ValueError as err:
                print("Error:", err)

        try:
            output = enigma_process(
                text=text,
                pool_rotors=pool_rotors,
                rotor_selection=rotor_selection,
                start_offsets=start_offsets,
                plugboard_map=plugboard_map,
                mode=mode,
            )
        except ValueError as err:
            print("Error:", err)
            continue

        label = "Cipher text:" if mode == "e" else "Decrypted text:"
        print(label, output)
        print("-" * 40)


if __name__ == "__main__":
    main()



