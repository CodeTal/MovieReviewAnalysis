"""One explicit aspect reference per retained sentence; independent of topic membership."""
import json
import re

import numpy as np
import pandas as pd

from refined_sample import OUT


# Intentionally specific references. Multiplicity is by distinct aspect, not word count.
# For example, "the acting and dialogue were great" abstains, while "actors and cast" agrees.
REFERENCES = {
    "Acting and casting": r"\b(?:acting|overact(?:ing|ed)?|actors?|actresses|actress|cast(?:ing)?|miscast|performances?|plays? (?:his|her|the) role)\b",
    "Plot and resolution": r"\b(?:plot(?:s|line|lines|ting)?|storylines?|story arcs?|twist ending|ending|narrative structure|storytelling)\b",
    "Characterization": r"\b(?:characteri[sz]ation|character development|character arcs?|well[- ]developed characters?|under[- ]developed characters?|one[- ]dimensional characters?|character depth)\b",
    "Screenwriting and dialogue": r"\b(?:screenplay|screenwrit(?:ers?|ing)|dialog(?:ue)?s?|script(?:s|writing)?)\b",
    "Direction": r"\b(?:direct(?:ion|ing|ors?)|well[- ]directed|poorly[- ]directed)\b",
    "Pacing and runtime": r"\b(?:pacing|pace(?:d)?|running time|runtime|too (?:long|slow|short)|drag(?:s|ged)? on)\b",
    "Cinematography and design": r"\b(?:cinematograph\w*|camera ?work|camera angles?|lighting|costume design|set design|production design|beautifully shot|well[- ]shot)\b",
    "Music and sound": r"\b(?:soundtrack|musical score|film score|orchestral score|background music|theme (?:music|song)|songs?|sound (?:design|mix(?:ing)?|editing|effects))\b",
    "Humor": r"\b(?:humou?r|hilarious|unfunny|jokes?|punchlines?|comic timing|laugh[- ]out[- ]loud|made me laugh|funny moments?)\b",
    "Effects and animation": r"\b(?:cgi|computer[- ]generated|special effects|visual effects|practical effects|animation|stop[- ]motion)\b",
    "Action set pieces": r"\b(?:action (?:scenes?|sequences?|set pieces?)|fight (?:scenes?|sequences?|choreography)|battle (?:scenes?|sequences?)|stunt(?:s|work|men|women))\b",
    "Originality and adaptation": r"\b(?:adaptation|adapted from|remake|sequel|prequel|faithful to (?:the|its) (?:book|novel|original)|compared (?:with|to) the original|unoriginal|originality)\b",
    "Horror and scare appeal": r"\b(?:scary|creepy|creepiness|jump scares?|scare factor|frightening|gave me (?:the )?chills|scared me|suspenseful)\b",
    "Relationships and chemistry": r"\b(?:romance|on[- ]screen chemistry|chemistry between|romantic (?:chemistry|relationship)|love story)\b",
    "Family audience fit": r"\b(?:family[- ]friendly|kid[- ]friendly|child[- ]friendly|family viewing|for (?:young(?:er)? )?(?:kids|children)|all ages|whole family|suitable for (?:adults|children|kids))\b",
}


def explicit():
    s = pd.read_json(OUT / "retained.jsonl.gz",lines=True)
    labels = list(REFERENCES)
    hits = np.stack([s.masked_text.str.contains(pattern, flags=re.I, regex=True).to_numpy() for pattern in REFERENCES.values()],axis=1)
    n = hits.sum(axis=1)
    one = n==1
    result=s.loc[one,["review_id","sentence_id"]].copy()
    result["aspect"]=np.asarray(labels)[hits[one].argmax(axis=1)]
    result.to_csv(OUT/"explicit_aspect_codes.csv.gz",index=False)
    summary={"total":len(s),"no_reference":int((n==0).sum()),"conflicts":int((n>1).sum()),"assigned":len(result),
             "counts":result.aspect.value_counts().to_dict()}
    (OUT/"explicit_aspect_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    explicit()
