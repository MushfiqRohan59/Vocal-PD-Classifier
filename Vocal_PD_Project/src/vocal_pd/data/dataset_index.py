from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class DatasetIndexBuilder:
    """
    Build an index of audio files for Pipeline 1.

    Expected folder layout:
        audio_root/
            HC_AH/
                *.wav
            PD_AH/
                *.wav

    Output columns:
        - sample_id
        - filepath
        - group
        - label
    """
    audio_root: Path

    def build(self) -> pd.DataFrame:
        """
        Recursively scan for WAV files and build a standardized index.

        The scan is recursive because the dataset stores files inside class
        subfolders rather than directly under audio_root.
        """
        audio_root = Path(self.audio_root)

        if not audio_root.exists():
            raise FileNotFoundError(f"audio_root does not exist: {audio_root}")

        wav_files = sorted(audio_root.rglob("*.wav"))
        print(f"[DEBUG] Found {len(wav_files)} wav files under {audio_root}")

        if not wav_files:
            return pd.DataFrame(columns=["sample_id", "filepath", "group", "label"])

        rows: list[dict[str, object]] = []
        for wav_path in wav_files:
            group_name = wav_path.parent.name.strip()
            label = self._label_from_group(group_name)

            rows.append(
                {
                    "sample_id": wav_path.stem.strip(),
                    "filepath": str(wav_path.resolve()),
                    "group": group_name,
                    "label": label,
                }
            )

        df = pd.DataFrame(rows)

        # Drop duplicate sample IDs if any exist. The first occurrence is kept
        # because duplicate IDs would break downstream merges and model inputs.
        df = df.drop_duplicates(subset=["sample_id"], keep="first").reset_index(drop=True)

        return df

    @staticmethod
    def _label_from_group(group_name: str) -> int:
        """
        Map folder names to binary labels.

        Current convention:
            HC_AH -> 0
            PD_AH -> 1
        """
        group_upper = group_name.upper()

        if group_upper == "HC_AH":
            return 0
        if group_upper == "PD_AH":
            return 1

        raise ValueError(
            f"Unknown group folder '{group_name}'. "
            f"Expected one of: HC_AH, PD_AH"
        )