"""
Generator zbiorów danych NSynth z kontrolowanymi rejestrami MIDI:
1. Wspólny rejestr (In-Distribution): MIDI 48-59 (C3-B3, 1 oktawa)
2. Natural Low OOD: MIDI 36-47 (oktawa niżej)
3. Natural High OOD: MIDI 60-71 (oktawa wyżej)
"""

import os
import torch
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

TARGET_FAMILIES = {0: "Bass", 1: "Brass", 3: "Guitar", 4: "Keyboard"}
CLASS_NAMES = ["Bass", "Brass", "Guitar", "Keyboard"]
CLASS_MAP = {0: 0, 1: 1, 3: 2, 4: 3}


def extract_split(df, min_pitch, max_pitch, samples_per_class=50, seed=42):
    sub = df[(df["pitch"] >= min_pitch) & (df["pitch"] <= max_pitch)].copy()
    waveforms = []
    labels = []
    pitches = []

    for fam_id, target_idx in CLASS_MAP.items():
        fam_df = sub[sub["instrument_family"] == fam_id]
        if len(fam_df) < samples_per_class:
            selected = fam_df
        else:
            selected = fam_df.sample(n=samples_per_class, random_state=seed)

        for _, row in selected.iterrows():
            arr = np.array(row["audio"]["array"], dtype=np.float32)
            # Przycięcie/dopełnienie do dokładnie 64000 próbek (4.0s @ 16kHz)
            if len(arr) < 64000:
                arr = np.pad(arr, (0, 64000 - len(arr)))
            else:
                arr = arr[:64000]

            waveforms.append(arr)
            labels.append(target_idx)
            pitches.append(int(row["pitch"]))

    return {
        "waveforms": waveforms,
        "labels": labels,
        "pitches": pitches,
        "class_names": CLASS_NAMES,
        "midi_range": (min_pitch, max_pitch)
    }


def create_register_datasets(
    output_dir=None,
    samples_common=50,
    samples_ood=35
):
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))
    print("Pobieranie/ładowanie test.parquet z jg583/NSynth...")
    parquet_path = hf_hub_download("jg583/NSynth", "data/test/test.parquet", repo_type="dataset")
    
    print("Wczytywanie tabeli metadanych...")
    table = pq.read_table(parquet_path)
    df = table.to_pandas()
    df = df[df["instrument_family"].isin(TARGET_FAMILIES.keys())]

    os.makedirs(output_dir, exist_ok=True)

    # 1. Zbiór In-Distribution (wspólne okno 1 oktawy: MIDI 48-59)
    print(f"\n1. Ekstrakcja wspólnego rejestru treningowego (MIDI 48-59, po {samples_common} na klasę)...")
    common_data = extract_split(df, 48, 59, samples_per_class=samples_common)
    common_path = os.path.join(output_dir, "nsynth_subset_200.pt")
    torch.save(common_data, common_path)
    print(f"  Zapisano {len(common_data['labels'])} próbek do: {common_path}")

    # 2. Naturalne zbiory OOD (bez żadnego DSP)
    print(f"\n2. Ekstrakcja zbiorów Natural OOD (po {samples_ood} na klasę)...")
    low_ood = extract_split(df, 36, 47, samples_per_class=samples_ood)
    high_ood = extract_split(df, 60, 71, samples_per_class=samples_ood)

    natural_ood_data = {
        "low_ood": low_ood,
        "high_ood": high_ood
    }
    natural_path = os.path.join(output_dir, "nsynth_natural_ood.pt")
    torch.save(natural_ood_data, natural_path)
    print(f"  Zapisano zbiory Natural OOD do: {natural_path}")
    print(f"    - Low OOD (MIDI 36-47): {len(low_ood['labels'])} próbek")
    print(f"    - High OOD (MIDI 60-71): {len(high_ood['labels'])} próbek")

    print("\n[OK] Generowanie zbiorów zakończone sukcesem!")


if __name__ == "__main__":
    create_register_datasets()
