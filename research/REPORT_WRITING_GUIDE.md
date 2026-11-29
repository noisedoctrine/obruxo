# Research Report Writing Guide

## Core principles

A research report should explain what we wanted to learn, how we investigated it, what we found, and what the findings mean. Write for a technically competent reader who understands the project but has not participated in the experiment.

Prioritize clarity, analytical depth and relevance over length. Include detail where it improves understanding or supports a conclusion. These are principles, not mandatory sections or a report template.

## Organize around research questions

- State the research question in simple, concrete language. Explain why it matters and how the experiment addresses it.
- Distinguish primary research questions from auxiliary questions. Address the primary questions first and in sufficient depth before expanding into secondary findings.
- Organize around what we are trying to understand, rather than the chronological order of experiments. Several experiments may answer one question; one experiment may inform several questions.
- Present the main measured finding and its practical implication early. If no empirical result exists, say so.

## Explain the experimental design

For each substantive experiment, make the following clear where applicable:

- **X:** What information is supplied to the model?
- **Y:** What is the ground truth?
- **Architecture:** How does information flow through the model? Which components are trainable and which are frozen?
- **Training objective:** What is the model explicitly trained to optimize?
- **Evaluation metric:** How do we determine whether the model succeeds? Identify primary and secondary metrics, what they measure, their units and whether higher or lower is better.
- **Comparison:** What alternatives or baselines are evaluated, and what changes or stays fixed?

Explicitly distinguish the training target from the evaluation target when they differ. If there is no training, say so. Describe the sample sizes, denominators and independent input diversity (for example, 1,548 queries from 129 presets × 12 MIDI performances are not 1,548 independent performances).

Use concrete examples when an abstract explanation is insufficient. Name models and components according to the direction of data flow where appropriate.

## Analyze results rather than merely reporting them

Present the relevant evidence and explain its implications.

- Identify meaningful differences, trends, reversals, plateaus and unexpected findings.
- Quantify the magnitude of differences rather than relying on adjectives.
- Compare against meaningful baselines and earlier experiments at matched conditions where possible.
- Investigate disagreements between metrics and explain what each metric measures.
- Connect findings across experiments when doing so improves understanding.
- Consider whether the experimental design actually answers the stated research question.

Do not mistake a numerical improvement for a meaningful improvement, or a plausible explanation for an established finding.

## Present evidence visually

Choose the presentation format that best communicates the finding.

- **Charts:** Comparisons, rankings, learning curves, distributions, relationships and trends.
- **Tables:** Precise numerical results, experimental configurations and multidimensional comparisons.
- **Diagrams:** Model architecture and data flow when difficult to explain succinctly in prose.
- **Prose:** Interpretation, reasoning and implications.

Prefer charts over tables when the reader primarily needs to understand relative differences or patterns. Present a compact comparison of the primary results and relevant matched baselines near the beginning when applicable; keep the opening scannable.

Use descriptive labels, consistent model names, appropriate scales, sensible numerical precision and clear metric directionality. Include uncertainty where relevant. Avoid redundant per-arm tables or duplicating the same information across charts, tables and prose unless each serves a distinct purpose.

Every visualization should help answer a research question.

## Distinguish evidence from interpretation

Clearly separate what the experiment directly establishes, what the results suggest, plausible explanations and questions that remain unanswered.

Explain material limitations, confounding factors, incomplete comparisons and uncertainty in the context of the findings they affect. Distinguish statistically supported findings from numerical differences, exploratory comparisons from independent confirmation, and proxy metrics from downstream quality. State what the uncertainty covers and what it does not.

Do not generalize beyond the evidence. Equally, do not bury clear findings beneath excessive caveats. Engineering success is not evidence of model quality.

## Draw conclusions that inform decisions

Return to the original research questions and answer them directly. Explain which approaches remain promising, which are poorly supported, and why. State missing conditions and untested capabilities. Do not equate the best tested model with the best possible model.

Where further research is warranted, identify the unresolved question before proposing another experiment. Distinguish scientific conclusions from decisions driven by computational cost, implementation constraints or resource availability.

## Writing style and reproducibility

- Use plain, precise language. Define unfamiliar technical terms when first introduced.
- Prefer concrete explanations over abstract terminology. Be technically rigorous without being unnecessarily formal.
- Avoid rhetorical flourishes, promotional language and clever phrasing that obscures meaning.
- Use headings that communicate the question or subject being investigated.
- Keep the methodology needed to understand the findings in the main narrative. Move detailed statistical procedures, inventories, render QA, cache reuse, installation, implementation details and provenance to a reproducibility section or linked appendix where appropriate. Link machine-readable evidence.
- Report engineering metrics prominently only when they are research decision criteria.

Scale the report to the complexity and significance of the research. A concise report that answers its research questions convincingly is preferable to a comprehensive report that obscures them.

Project-specific requirements for PR summaries and Vital-control scope reporting remain in [AGENTS.md](../AGENTS.md#research-findings-and-experiment-reporting).
