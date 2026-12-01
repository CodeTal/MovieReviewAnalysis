"""Measure known-title/credited-name strings still visible after masking."""
import json

import pandas as pd

from refined_sample import DATA, OUT
from refined_sentences import metadata_masks


def main():
    retained = pd.read_json(OUT / "retained.jsonl.gz", lines=True)
    groups = retained.groupby("item_id")
    ids = set(retained.item_id)
    counts = {"title": [0,0], "full_name": [0,0], "surname": [0,0]}
    with (DATA / "raw/metadata.json").open() as file:
        for line in file:
            meta = json.loads(line)
            movie = meta["item_id"]
            if movie not in ids:
                continue
            text = groups.get_group(movie)
            for (field, out), pattern in zip(counts.items(), metadata_masks(meta)):
                if pattern is None:
                    continue
                for i, col in enumerate(["text","masked_text"]):
                    # Remove inserted placeholders before checking surviving strings.
                    sequence = text[col] if i==0 else text[col].str.replace(r"\[(?:TITLE|NAME)\]", " ", regex=True)
                    out[i] += int(sequence.str.contains(pattern).sum())
    result=pd.DataFrame(counts,index=["sentences_matching_before","sentences_matching_after"]).T
    result.index.name="kind"
    result.to_csv(OUT/"mask_string_audit.csv")
    print(result)


if __name__=="__main__":
    main()
