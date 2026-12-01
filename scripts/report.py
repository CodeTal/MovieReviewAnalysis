"""Build the three-page results report from verified analysis tables."""
import json
from pathlib import Path

import matplotlib
import pandas as pd
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs"
REF = OUT/"refined"
SEG = OUT/"segments"
MAIN = OUT/"main"
AUDIT = OUT/"audit"
DEST = ROOT/"output/pdf/movie-review-findings.pdf"
INK = "#19313a"
TEAL = "#126360"
MUTED = "#4a646e"
PAPER = "#f1f5f3"
RULE = "#ccd7d6"


def font_setup():
    fonts = Path(matplotlib.get_data_path())/"fonts/ttf"
    for name,file in [("Body","DejaVuSans.ttf"),("Bold","DejaVuSans-Bold.ttf"),("Title","DejaVuSerif.ttf")]:
        pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
    pdfmetrics.registerFontFamily("Body",normal="Body",bold="Bold")


def p(text, size=10, space=6, color=INK):
    return Paragraph(text,ParagraphStyle("body",fontName="Body",fontSize=size,leading=size*1.45,
                                         textColor=colors.HexColor(color),spaceAfter=space))


def heading(s):
    return Paragraph(s,ParagraphStyle("section",fontName="Bold",fontSize=13,leading=16,
                                     textColor=colors.HexColor(TEAL),spaceBefore=9,spaceAfter=5))


def title(s):
    return Paragraph(s,ParagraphStyle("title",fontName="Title",fontSize=26,leading=31,
                                      textColor=colors.HexColor(INK),spaceAfter=11))


def table(head, rows, widths, size=9):
    h=[p(f"<b>{x}</b>",size-0.4,0,TEAL) for x in head]
    body=[[p(str(x),size,0) for x in row] for row in rows]
    t=Table([h]+body,colWidths=widths,hAlign="LEFT")
    t.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor(PAPER)),
        ("LINEBELOW",(0,0),(-1,-1),.35,colors.HexColor(RULE)),
        ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
        ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),5)]))
    return t


def read_json(f):
    return json.loads(f.read_text())


def ci(v):
    return f"{v.difference:+.3f} bits (95% interval {v.ci_low:+.3f} to {v.ci_high:+.3f})"


def render():
    font_setup()
    DEST.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(DEST),pagesize=letter,invariant=1,leftMargin=44,rightMargin=44,topMargin=51,bottomMargin=46,
                          title="What divides movie reviewers?",author="Tag Genome 2021 analysis")
    story=[]
    d=pd.read_csv(MAIN/"divergence.csv").set_index(["variant","metric"])
    row=d.loc["all_coded","js_bits"]
    declared=d.loc["stated_sign_only","js_bits"] if ("stated_sign_only","js_bits") in d.index else None
    override=d.loc["override_with_stated_sign","js_bits"]
    explicit=d.loc["explicit_aspect_terms","js_bits"]
    remove=d.loc["excluding_acting_and_casting","js_bits"]
    original=d.loc["topic_only_before_confirmation","js_bits"]
    book=pd.read_csv(REF/"codebook_final.csv")
    cover=pd.read_csv(MAIN/"coverage.csv").set_index("review_sign")
    coded=cover.coded_sentences.sum()
    conc=d.loc["concordant_sentence_sign","js_bits"]
    draws=d.loc["all_coded","draw_mismatch"]
    story.extend([
        title("What divides movie reviewers?"),
        p("Evaluative aspects in IMDb reviews and rating preferences in MovieLens",11,12,MUTED),
        p(f"<b>Negative reviews of the same movie differed more in the aspects they discussed.</b> "
          f"Across {int(row.movies):,} movies, the mean distance was {row.negative:.3f} for negative reviews "
          f"and {row.positive:.3f} for positive reviews. The paired difference was {ci(row)}.",12,7),
        p(f"One way to interpret the gap is to pick two reviews of the same film and draw one coded mention from each. "
          f"The mentions concerned different aspects {100*draws.negative:.1f}% of the time for negative reviews and "
          f"{100*draws.positive:.1f}% for positive reviews. Negative reviews were more divergent for {row.fraction_negative_higher:.0%} of sampled movies."),
        heading("Comparing reviews of the same movie"),
        p(f"Each review contributed a distribution over {len(book)} aspects. We averaged Jensen–Shannon divergence over distinct same-sign review pairs, "
          f"then weighted movies equally. Zero means identical aspect shares and one means no overlap. The main estimate used "
          f"{int(row.negative_reviews):,} negative and {int(row.positive_reviews):,} positive reviews with a confirmed aspect and at least two reviews per sign per film. "
          f"A confirmed aspect was available for {cover.loc['negative','coded_reviews']/cover.loc['negative','selected_reviews']:.0%} of sampled negative reviews and "
          f"{cover.loc['positive','coded_reviews']/cover.loc['positive','selected_reviews']:.0%} of positive reviews."),
        Image(str(MAIN/"divergence.png"),width=495,height=163),
        p("Points show negative minus positive divergence. Lines are 95% percentile intervals from 5,000 paired movie bootstrap draws. One and two mentions per review are exact averages over possible draws.",8.1,5,MUTED),
        heading("How much depends on the measurement?"),
        p(f"Using explicit aspect phrases alone gave {ci(explicit)}. Omitting acting and casting yielded {ci(remove)}. "
          f"Overriding inferred polarity wherever a clear ten-point score appeared in the text gave {override.difference:+.3f} bits. "
          + (f"The score-only comparison had just {int(declared.movies)} qualifying movies, too few for a reliable separate test." if declared is not None else "The score-only subset had insufficient paired support.")),
        p("These distances describe differences in the aspects reviewers mention. Two reviewers can discuss the same aspect for very different reasons. Neither their identities nor their original IMDb star ratings are supplied.",9,0,MUTED),
        PageBreak(),
    ])
    comp=pd.read_csv(MAIN/"matched_comparison.csv").set_index("model")
    s=pd.read_csv(MAIN/"aspect_shares_by_movie.csv.gz").query("variant=='all_coded'").groupby("review_sign").mean(numeric_only=True)
    retained=read_json(REF/"coding_summary.json")["sentences"]
    checks=pd.read_csv(AUDIT/"verified_aspect_audit_summary.csv").query("aspect=='all'")
    precision=checks.case_mix_weighted_match
    local_sign=checks.case_mix_weighted_local_sign_match
    initial=pd.read_csv(AUDIT/"aspect_audit_summary.csv").query("aspect=='all'").matches
    def comparison_line(key,name):
        v=comp.loc[key]
        return [name,f"{v.same_movie_match:.1%}",f"{v.different_movie_match:.1%}",f"{v.adjusted_excess:.3f}"]
    story.extend([
        title("Which aspects came through?"),
        p(f"Acting and casting occupied {s.loc['positive','Acting and casting']:.1%} of the coded aspect mix in positive reviews and "
          f"{s.loc['negative','Acting and casting']:.1%} in negative ones. Plot and resolution showed the reverse pattern "
          f"({s.loc['negative','Plot and resolution']:.1%} negative, {s.loc['positive','Plot and resolution']:.1%} positive), as did pacing "
          f"({s.loc['negative','Pacing and runtime']:.1%} versus {s.loc['positive','Pacing and runtime']:.1%})."),
        heading("Whole reviews and evaluative sentences"),
        p("The full BERTopic baseline used all 2,624,608 original reviews. A 40,000-review sample supplied the TF-IDF/SVD representation. "
          "All reviews contributed to clustering and class-based TF-IDF. Some of its 64 topics captured franchises. The Dark Knight supplied 19.9% of the Batman/Joker topic."),
        p("We drew 1,500 of 9,734 TagDL films and sampled up to 48 candidate reviews per film. An SST-2 sentiment model scored review text. At thresholds of 0.20 and 0.80 we retained 3–8 reviews per sign in 1,429 films. "
          "We screened sentences for evaluation, masked titles and people using the credits and named entities, and fit one pooled MiniLM BERTopic model. "
          "All 96 sentence topics spanned at least 92 effective movies. Only 44 of 96 topics in a matched whole-review MiniLM fit met the same cross-movie criteria."),
        table(["Model on the same eligible reviews","Same film","Different films","Adjusted excess"],[
          comparison_line("whole_review_baseline","Whole reviews, full baseline"),
          comparison_line("matched_whole_review_semantic","Whole reviews, matched MiniLM"),
          comparison_line("refined_all_raw_topics","Sentences, all 96 fine topics"),
          comparison_line("refined_mapped_raw_topics","Sentences, fine topics with confirmed aspects"),
          comparison_line("refined_aspects","Sentences, merged aspects")],[236,87,90,97],8.4),
        p("Match means two topic draws have the same label. Adjusted excess measures the additional same-film agreement above the different-film rate, scaled by its possible maximum. Merging topics also changes their granularity.",8.0,5,MUTED),
        heading("Coverage and validation"),
        p(f"The codebook merges {int(book.n_topics.sum())} fine topics. Acting and casting combines 11, including clusters with 41% and 91% positive local sentences. "
          f"The 15 aspects also cover writing, characters, direction, visuals, effects, sound, humor, action, originality, horror, family fit and relationships. "
          f"Of 277,476 sentences, {retained:,} passed screening, 41,363 received an initial aspect, and {coded:,} passed the final evidence check. Unmapped topics often expressed a verdict without a reason or retold events."),
        p(f"Two blinded Codex readings supported only {initial.min()}–{initial.max()} of 75 initial topic-based assignments. We added a valence-neutral entailment check of the proposed aspect. "
          f"Across 90 fresh sentences, six per aspect, the readers supported 73 and 77 labels. Support was {precision.min():.0%}–{precision.max():.0%} after weighting by aspect frequency. "
          f"Local polarity agreement was {local_sign.min():.0%}–{local_sign.max():.0%}. Relationships and chemistry remained weak (one or two of six supported). The original topic-only estimate was {original.difference:+.3f} bits."),
        p("Both readings identified evaluation in 36/40 retained sentences and 17–18/40 discarded sentences. A whole-review check found 33/40 clear matching verdicts. "
          "Among 2,749 confident predictions with a clear closing ten-point score, 91.2% agreed. The audits are small or selective; none is independent human validation.",8.9,0,MUTED),
        PageBreak(),
    ])
    fit=read_json(SEG/"fit.json")
    var=fit["rating_disagreement"]["user_bias_adjusted_rating"]
    e=pd.read_csv(SEG/"aspect_entropy.csv").query("mode=='concordant'").set_index("sign")
    pos,neg=e.loc["positive"],e.loc["negative"]
    cc=pd.read_csv(SEG/"common_exposure_entropy.csv").set_index("sign")
    ctr=pd.read_csv(SEG/"segment_aspect_contrasts.csv").query("mode=='concordant' and sign=='positive'").copy()
    sel=ctr.loc[ctr.segment1_minus_2.abs().idxmax()]
    higher="first" if sel.segment1_minus_2>0 else "second"
    sgn=1 if higher=="first" else -1
    # The file includes the nested review-and-film bootstrap when available.
    lo=sel.get("nested_ci_low",sel.ci_low)*100*sgn
    hi=sel.get("nested_ci_high",sel.ci_high)*100*sgn
    def entropy_line(name,x):
        return [name,f"{x.within_movie_fraction:.1%}",f"{x.between_movies_within_segment_fraction:.1%}",f"{x.between_segments_fraction:.3%}"]
    story.extend([
        title("Segments differ in taste"),
        p(f"We sampled 41,089 of 247,383 MovieLens users by a stable user hash, averaged repeat ratings for the same user and movie, and held out a quarter of user–movie pairs. "
          f"Among {fit['segmented_users']:,} sufficiently active users, two clusters of residual rating patterns gave the best eligible silhouette ({.11062:.2f}). "
          f"Reassigning users from held-out history reproduced {fit['split_history_agreement']:.0%} of labels. Segment-specific movie effects reduced held-out RMSE from "
          f"{fit['baseline_rmse']:.3f} to {fit['segment_rmse']:.3f} stars. These are broad preference groups."),
        p("The larger group (9,241 users) rated films with high special-effects and action TagDL scores relatively more favorably (across-film correlations 0.45 and 0.36). "
          "The other 7,990 favored independent films and character studies (0.62 and 0.56). These are movie-level tag scores; the clusters were learned from ratings alone."),
        heading("Where the disagreement sits"),
        p(f"On 5,569 movies with at least eight held-out ratings per segment, segment means accounted for {var['between_fraction']:.2%} of within-movie star variance after adjusting for rating generosity "
          f"(95% movie interval {var['ci'][0]:.2%}–{var['ci'][1]:.2%}). For aspect diversity, each user's liked films (at least four stars) received their positive IMDb review profile. Disliked films (two stars or fewer) received their negative profile. We used sentences with matching local and review polarity."),
        table(["Linked IMDb content","Within movies","Across movies in segments","Between segments"],[
            entropy_line("Praise for liked films",pos),entropy_line("Criticism of disliked films",neg)],[157,90,150,113],8.6),
        p(f"Shares partition the entropy of a coded aspect draw. Within-movie diversity includes both variation across reviews and the multiple aspects a single review can mention. The film-and-review bootstrap interval for the between-segment share was "
          f"{pos.nested_between_segments_ci_low:.3%}–{pos.nested_between_segments_ci_high:.3%} for praise and {neg.nested_between_segments_ci_low:.3%}–{neg.nested_between_segments_ci_high:.3%} for criticism.",8.0,4,MUTED),
        p(f"The largest praise difference was {sel.aspect.lower()}, {abs(sel.segment1_minus_2)*100:.2f} percentage points higher in the {higher} segment's film profiles "
          f"(exploratory interval {min(lo,hi):+.2f} to {max(lo,hi):+.2f} points). Giving commonly rated movies equal prior exposure yielded "
          f"between-segment shares of {cc.loc['positive','between_segments_fraction']:.3%} for praise and {cc.loc['negative','between_segments_fraction']:.3%} for criticism."),
        heading("What the linkage permits"),
        p(f"The match covered {int(pos.linked_ratings):,} liked and {int(neg.linked_ratings):,} disliked held-out ratings ({pos.linked_fraction:.1%} and {neg.linked_fraction:.1%} of eligible ratings). "
          "IMDb reviewers and MovieLens raters have no shared identifier. A film has one praise profile and one criticism profile shared by every segment. Differences therefore arise through movie portfolios. Individual members’ reasons for liking or disliking the same movie remain unobserved."),
        p("Selection favors TagDL films with enough reviews of both signs and active MovieLens raters. The filter missed implicit judgments, and the English-language screen limits generalization. "
          "Sparse movie profiles can inflate apparent differences between films. Intervals condition on the fitted labels and codebook.",8.8,5,MUTED),
        p('Data from Tag Genome 2021 · CC BY-NC 3.0. Kotkov, Maslov &amp; Neovius (2021), <link href="https://doi.org/10.1145/3404835.3463019">doi:10.1145/3404835.3463019</link>. '
          'Vig, Sen &amp; Riedl (2012), <link href="https://doi.org/10.1145/2362394.2362395">doi:10.1145/2362394.2362395</link>.',7.8,0,MUTED)
    ])
    def furniture(c,d):
        c.setFillColor(colors.HexColor(TEAL)); c.setFont("Bold",8)
        c.drawString(50,762,"TAG GENOME 2021"); c.setFillColor(colors.HexColor(MUTED)); c.setFont("Body",8)
        c.drawRightString(562,762,"Movie review study")
        c.setStrokeColor(colors.HexColor(RULE)); c.line(50,751,562,751); c.line(50,38,562,38)
        c.drawString(50,23,"Research report  ·  December 2026"); c.drawRightString(562,23,f"{d.page}")
    doc.build(story,onFirstPage=furniture,onLaterPages=furniture)
    count = len(PdfReader(str(DEST)).pages)
    print(f"Wrote {DEST} ({count} pages)")
    assert count == 3, "Report overflow; inspect page breaks before delivery."


if __name__=="__main__":
    render()
