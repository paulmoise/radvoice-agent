# RadVoice — Real-time audio-grounded clinical fact verification for radiology report drafting

**Research question.** Can a system detect clinically meaningful errors while a radiologist is still drafting a report, early enough to correct them without disrupting dictation?

**Status.** Proposed research protocol. No models have been benchmarked. The numerical targets below are experimental goals, not validated clinical thresholds.

Start with [EGD-CXR](https://physionet.org/content/egd-cxr/1.0.0/) for real dictation, [ReXErr](https://physionet.org/content/rexerr-v1/1.0.0/) for controlled errors and [RadGraph-XL](https://physionet.org/content/radgraph-xl/1.0.0/) for structured clinical facts. Focus the first demonstration on laterality, negation, measurements, hallucinated findings and contradictions between findings and the impression.

The first prototype checks whether the draft faithfully represents the dictation and whether the report is internally consistent. **Faithful transcription cannot establish whether the radiologist's observation is correct.** Checking the observation itself requires independent evidence such as images and expert review.

## 1. Live workflow

| Time | Radiologist dictates | Agent behavior |
|---|---|---|
| 00:03 | “There is a 12 mm nodule in the right upper lobe.” | Records the finding and audio interval |
| 00:08 | “No pleural effusion.” | Records the negative finding |
| 00:15 | “Previously measured at 8 mm.” | Records the dictated comparison and checks the previous report if available |
| 00:22 | “Conclusion, stable 12 mm left upper lobe nodule.” | Flags a laterality conflict and a comparison worth reviewing |
| 00:26 | “Correction, right upper lobe.” | Updates the conclusion and resolves the laterality alert |

The report editor presents the evidence alongside the draft.

> **Laterality inconsistency**
>
> Findings — Right upper lobe  
> Conclusion — Left upper lobe
>
> [Review] [Replay audio] [Dismiss]

> **Comparison requires verification**
>
> Current measurement — 12 mm  
> Previous measurement as dictated — 8 mm  
> Dictated evolution — Stable
>
> [Review comparison] [View previous report] [Dismiss]

The comparison alert assumes the measurements refer to the same lesion. The difference alone does not establish progression. Show whether the prior value came from speech or an independently retrieved report. Leave clinical decisions and report edits to the radiologist.

### Five levels of verification

| Level | Evidence compared | Example | Estimated difficulty |
|---|---|---|---|
| L1 | Audio and transcript | “15 mm” transcribed as “50 mm” | Medium |
| L2 | Dictation and generated report | Generator adds an undictated finding | Medium |
| L3 | Statements within the report | Right in findings, left in conclusion | Medium |
| L4 | Patient history and previous reports | Incorrect prior measurement | High |
| L5 | Medical images and report | Imaging does not support a described finding | Very high |

Begin with L1–L3. Add L4 after validating patient, study and lesion matching. Evaluate L5 separately with independent visual evidence and clinical validation.

## 2. Architecture

The starting point is the supplied 128-slide NVIDIA Nemotron Voice Agent tutorial, `2026-Nemotron-Voice-Agent-Tutorial-SLT-Public (1).pdf`. Page numbers refer to the PDF.

| Pages | Topic | Application |
|---|---|---|
| 9–13 | Pipecat, modular agents and evaluation | Assemble and replay the pipeline |
| 17–20 | Streaming versus whole-turn recognition | Test two-pass transcription and pause handling |
| 27–35 | Cache-aware streaming ASR | Evaluate live dictation latency |
| 33 | Multilingual Nemotron ASR | Test French dictation |
| 43 | ASR model selection | Choose recognition baselines |
| 123–126 | Synthetic audio, alignment and noise | Generate controlled speech tests |

Adapt the tutorial's cascaded architecture so that the verifier receives evidence independently of the report generator.

```mermaid
flowchart TD
    A[Microphone or replay] --> B[Streaming Nemotron ASR]
    A --> C[Audio buffer]
    B --> D[Live transcript]
    C --> E[Second-pass ASR]
    D --> F[Clinical fact extraction]
    D --> G[Transcription verification]
    E --> G
    F --> H[Clinical fact memory]
    D --> I[Report drafting LLM]
    I --> J[Draft report]
    J --> K[Fact-checking engine]
    H --> K
    G --> K
    L[Previous reports and patient context] --> K
    K --> M[Evidence and confidence scoring]
    M --> N[Live report editor alerts]
```

### A. Streaming transcription

Page 33 lists French (France and Canada) and algorithmic latency settings of 80, 160, 320, 560 and 1,120 ms for `nvidia/nemotron-3.5-asr-streaming-0.6b`. Measure end-to-end latency separately. The tutorial's general speech benchmarks do not establish performance on radiology dictation.

| Model | Proposed role |
|---|---|
| Nemotron 3.5 ASR Streaming 0.6B | Live transcription |
| Parakeet TDT 0.6B v3 | Alternative buffered transcription baseline |
| Nemotron 3.5 Transcribe 30B A4B | Second-pass transcription candidate |
| Whisper large-v3 | Independent baseline |

**Dual-pass ASR experiment**

1. Continuously transcribe incoming audio and retain provisional hypotheses.
2. Retranscribe completed phrases with additional context from the audio buffer.
3. Compare the two transcripts, prioritizing disagreements about measurements, laterality, negation and clinical terms.
4. Attach the relevant audio interval to any unresolved disagreement.

```text
Streaming ASR    Nodule de quinze millimètres.
Second ASR       Nodule de cinquante millimètres.

Disagreement     15 mm vs 50 mm
Category         Measurement
Action           Request verification with audio replay
```

Both recognizers can make the same mistake. The original audio remains the primary evidence for what was said.

### B. Incremental clinical fact extraction

Maintain structured facts as the radiologist speaks. Reprocess affected statements when the transcript changes. For example, consider the phrase “Présence d'un nodule pulmonaire de 12 mm au niveau du lobe supérieur droit.”

```json
{
  "finding": "pulmonary_nodule",
  "anatomy": "upper_lobe",
  "laterality": "right",
  "measurement": {"value": 12, "unit": "mm"},
  "assertion": "present",
  "temporality": "current",
  "source": "dictation",
  "source_text": "Présence d'un nodule pulmonaire de 12 mm au niveau du lobe supérieur droit.",
  "section": "findings",
  "audio_start": 3.2,
  "audio_end": 7.8,
  "revision": 1,
  "status": "confirmed_transcript"
}
```

Retain the original words, audio timestamps in seconds, report section, source and revision history. A confirmed transcript means the recognition result has stabilized. It says nothing about diagnostic certainty. Track uncertainty, lesion identity and current versus prior measurements separately.

### C. Fact-checking engine

Use deterministic checks for explicit values and a semantic verifier for context-dependent discrepancies.

| Error category | Detection method |
|---|---|
| Left/right mismatch | Compare structured facts about the same finding |
| Measurement mismatch | Compare numeric values and dimensions |
| mm/cm confusion | Normalize units before comparison |
| Negation reversal | Extract clinical entities and verify negation scope |
| Findings/impression contradiction | Clinical natural language inference |
| Hallucinated finding | Match draft claims to source evidence |
| Missing important finding | Check coverage after section completion |
| Incorrect comparison | Retrieve and match prior findings |
| Anatomical inconsistency | Medical ontology and semantic verification |

Return structured alerts with both evidence spans. A mismatch should trigger review without silently changing the report.

```json
{
  "type": "laterality_contradiction",
  "source_evidence": "lobe supérieur droit",
  "draft_evidence": "lobe supérieur gauche",
  "status": "requires_review",
  "action": "highlight",
  "audio_timestamp": 3.2
}
```

### D. Live corrections

> « Nodule du poumon gauche… pardon, du poumon droit. »

Distinguish an unstable recognition hypothesis, a completed statement, an explicit correction, a genuine contradiction and an unfinished section. Test a short stabilization window before showing alerts. Keep superseded facts for tracing revisions, exclude them from active comparisons and retract alerts that no longer apply. Wait until a section closes before flagging omissions.

## 3. Related research

### Report error detection and clinical workflow

| Paper or project | Contribution to this experiment |
|---|---|
| [Preventing Errors in Laterality](https://pmc.ncbi.nlm.nih.gov/articles/PMC4359204/) (2015) | Highlights laterality terms before finalization. A close precedent for the editor interface. |
| [Improving Radiology Report Quality by Rapidly Notifying Radiologist of Report Errors](https://pubmed.ncbi.nlm.nih.gov/25694167/) (2015) | Automated error notification and workflow integration |
| [Detection of Errors in Radiology Reports Using a Large Language Model](https://www.rsna.org/media/press/i/2502) (2024, RSNA summary) | GPT-4 error detection as a proofreading baseline |
| [Large-Scale Validation of the Feasibility of GPT-4 as a Proofreading Tool for Head CT Reports](https://pubmed.ncbi.nlm.nih.gov/39873601/) (2025) | Clinical evaluation methodology for large-scale report proofreading |
| [ReXErr — Synthesizing Clinically Meaningful Errors in Diagnostic Radiology Reports](https://arxiv.org/abs/2409.10829) (2024) | Error taxonomy and controlled benchmark construction |
| [ACR Virtual Transcriptionist Dictation Assistant](https://www.acr.org/Data-Science-and-Informatics/AI-in-Your-Practice/AI-Use-Cases/Use-Cases/Virtual-Transcriptionist-Dictation-Assistant) | A related product use case from the American College of Radiology |

### Structured facts and clinical information extraction

- [RadGraph](https://physionet.org/content/radgraph/1.0.0/) provides clinical entity and relationship annotations.
- [RadGraph-XL](https://physionet.org/content/radgraph-xl/1.0.0/) extends expert annotation across a broader range of radiology domains.
- [RadGraph2](https://physionet.org/content/radgraph2-radiology-reports/1.0.0/) supports extraction of findings and temporal changes.
- [ReXErr implementation](https://github.com/rajpurkarlab/ReXErr-V1) provides resources for synthetic report corruption.

### Speech recognition in radiology

- [Syntactic and semantic errors in radiology reports associated with speech recognition software](https://pubmed.ncbi.nlm.nih.gov/26635322/) informs the clinical ASR error taxonomy.
- [Error rates in breast imaging reports comparing automatic speech recognition and dictation transcription](https://pubmed.ncbi.nlm.nih.gov/21940580/) informs transcription evaluation.
- [Multilingual feasibility of GPT-4o for automated Voice-to-Text CT and MRI report transcription](https://www.sciencedirect.com/science/article/pii/S0720048X24005436) addresses multilingual audio-to-report generation.

### Potential research contribution

Most work identified in this initial search evaluates completed reports or individual components. The proposed contribution combines streaming dictation, continuous fact extraction, audio-grounded verification, incremental consistency checks, spoken correction handling and latency-aware alerts. A comprehensive literature review is still needed before claiming novelty.

## 4. Datasets

### EGD-CXR — start here for real audio

[Eye Gaze Data for Chest X-rays on PhysioNet](https://physionet.org/content/egd-cxr/1.0.0/) contains 1,083 chest X-ray interpretations from one radiologist. The release includes real WAV and MP3 dictations, manually corrected transcripts, phrase timestamps, corresponding chest X-rays and eye-tracking data.

Representative layout, with filenames simplified for illustration:

```text
audio_segmentation_transcripts/
    <DICOM_ID>/
        audio.wav
        audio.mp3
        transcript.json
        ...
```

Replay recordings as microphone input to evaluate streaming recognition, clinically meaningful ASR errors, audio-grounded verification and detection delay. The images also support a later multimodal experiment. English dictation, a single reader and chest radiography limit generalization.

### ReXErr-v1 — controlled report errors

[PhysioNet dataset](https://physionet.org/content/rexerr-v1/1.0.0/) · [GitHub repository](https://github.com/rajpurkarlab/ReXErr-V1)

The dataset pairs original MIMIC-CXR reports with synthetically corrupted versions. It covers 12 error categories, with three sampled errors per corrupted report and sentence-level examples. Use it for contradiction detection, hallucination detection, localization, classification and evaluation of correction proposals.

| Illustrative reference | Corrupted draft |
|---|---|
| No pneumothorax | Small pneumothorax |
| Right pleural effusion | Left pleural effusion |
| Nodule measuring 8 mm | Nodule measuring 18 mm |

Evaluate naturally occurring errors separately. The injected errors do not measure clinical error prevalence.

### REFLACX — replay the timing of dictation

[REFLACX on PhysioNet](https://physionet.org/content/reflacx-xray-localization/1.0.0/) contains approximately 3,032 cases from five radiologists, with timestamped transcripts, gaze data, abnormality localization, annotations and associated chest radiographs.

Use it to simulate when evidence becomes available during dictation. Audio was recorded during collection, but the documented release lists timestamped transcription tables. Use EGD-CXR for raw audio. Some corrected word timings in REFLACX were interpolated.

### Dataset selection

| Dataset | Main purpose | Priority |
|---|---|---|
| [EGD-CXR](https://physionet.org/content/egd-cxr/1.0.0/) | Audio and transcript verification | First |
| [ReXErr-v1](https://physionet.org/content/rexerr-v1/1.0.0/) | Controlled clinical error detection | First |
| [REFLACX](https://physionet.org/content/reflacx-xray-localization/1.0.0/) | Incremental dictation simulation | First |
| [RadGraph-XL](https://physionet.org/content/radgraph-xl/1.0.0/) | Structured clinical information extraction | High |
| [RadGraph2](https://physionet.org/content/radgraph2-radiology-reports/1.0.0/) | Temporal and comparison verification | High |
| [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.1.0/) | Image and report pairs | High |
| [MIMIC-IV-Note](https://physionet.org/content/mimic-iv-note/2.2/) | Patient history and previous reports | High |
| [LVMED](https://repository.clarin.lv/repository/xmlui/handle/20.500.12574/117) | Latvian radiology speech recognition | Exploratory |

Several datasets require PhysioNet credentialing, training and data-use agreements. Plan access early and process restricted data only in authorized environments. Check patient and study overlap across MIMIC-derived datasets before creating train, validation and test splits.

## 5. Build a streaming benchmark

No single dataset identified here supplies all six components together. For each case, preserve the original audio, corrected transcription, live ASR hypotheses, evolving report, clinically reviewed errors and earliest timestamp at which each error becomes detectable.

### Experiment A — real audio replay

1. Replay EGD-CXR audio in 100 ms chunks at real-time speed.
2. Log provisional and final ASR hypotheses with timestamps.
3. Extract incremental facts and generate a versioned draft.
4. Run the verifier using only evidence available at that moment.
5. Compare the output with the corrected transcript and adjudicate ambiguous cases against the recording.

Keep the corrected transcript hidden from the live pipeline. Measure naturally occurring transcription and generation errors separately.

### Experiment B — controlled error injection

Apply the ReXErr methodology to drafts derived from EGD-CXR transcripts. The following are proposed test cases, not the official ReXErr taxonomy.

| Error | Original | Injected |
|---|---|---|
| Laterality | Right | Left |
| Negation | No fracture | Fracture |
| Measurement | 12 mm | 21 mm |
| Unit | 8 mm | 8 cm |
| Anatomy | Upper lobe | Lower lobe |
| Severity | Mild | Severe |
| Temporality | New | Stable |
| Omission | Finding present | Finding removed |
| Hallucination | No mention of effusion | Added effusion |
| Uncertainty | Possible | Definite |

Log the change and the earliest point at which the evidence supports an alert. Include clean reports, correct paraphrases, equivalent units and spoken self-corrections as negative controls. For ASR tests, use actual recognition output or controlled audio conditions. For drafting tests, inject errors into text. Report results separately.

### Experiment C — French radiology benchmark

The initial search did not identify a directly comparable public French corpus with real radiology audio, corrected transcripts and error annotations. If French is the target language, build a small evaluation corpus early.

| Component | Proposed initial size |
|---|---:|
| De-identified or fictional French reports | 500 |
| Synthetic audio dictations | 1,000 |
| Human-recorded dictations | 100–200 |
| Radiologist speakers | 5–10 |
| Controlled clinical errors | 2,000 |
| Error categories | 10–15 |

Include pauses, corrections, editing commands and references to previous examinations.

```text
Présence d'un nodule de douze millimètres…
Non, correction, de quinze millimètres.
À droite… pardon, à gauche.
Retour à la ligne. Conclusion.
Comparativement à l'examen du quinze mars…
```

Use the synthetic speech techniques on pages 123–126 of the tutorial for controlled development tests. Reserve independent human recordings and held-out speakers for estimating real-world performance.

## 6. Evaluation

Word error rate (WER) gives limited information about clinical consequences. Compare these two transcriptions.

```text
Reference      Absence de pneumothorax droit.
Prediction A   Absence d'un pneumothorax droit.
Prediction B   Présence de pneumothorax droit.
```

Both predictions contain a small textual change. Prediction B reverses the clinical meaning.

| Metric | What it measures |
|---|---|
| WER | General transcription accuracy |
| Clinical entity error rate | Incorrect, missing or added clinical terms |
| Negation accuracy | Preservation of presence versus absence |
| Laterality accuracy | Preservation of left versus right |
| Measurement accuracy | Preservation of values and units after normalization |
| Error detection precision | Proportion of alerts that identify real errors |
| Error detection recall | Proportion of errors detected |
| Critical error recall | Proportion of clinician-rated high-severity errors detected |
| Time to detection | Delay from sufficient evidence to the first correct visible alert |
| False alerts per report | Workflow disruption, including unnecessary alerts on clean reports |
| Self-correction handling | Unnecessary alerts and unresolved warnings after corrections |
| Report completion time | Effect on clinician productivity |

**Primary comparison.** Measure time to detection at a fixed false-alert rate. Report recall alongside delay so that missed errors remain visible. For a contradiction, start the clock when the conflicting statement becomes available. For an omission, start at the agreed section boundary. Count a persistent alert once across transcript revisions.

### Initial engineering targets

| Metric | Proposed target |
|---|---:|
| Streaming transcript latency | < 500 ms |
| Median alert latency after sufficient evidence | < 1.5 s |
| 95th percentile alert latency | < 3 s |
| Critical error recall | ≥ 95% |
| Alert precision | ≥ 90% |
| False alerts per report | < 0.2 |

These values guide experimentation. Clinical acceptance requires separate validation, including expert severity labels and workflow testing.

## 7. Experimental baselines

| System | Architecture |
|---|---|
| B0 | Streaming ASR without verification |
| B1 | Streaming ASR plus deterministic rules |
| B2 | LLM proofreading after report completion |
| B3 | Incremental LLM verification |
| B4 — proposed system | Dual-pass ASR, structured fact memory and incremental evidence-grounded verification |

**Hypothesis.** Incremental verification grounded in original dictation and structured clinical facts can detect clinically significant reporting errors earlier than post-dictation proofreading while maintaining a low false-alert rate.

Use identical audio and draft revisions for verifier comparisons. B0 establishes the underlying error burden. Repeat B4 without the audio verification layer to isolate its contribution. Select thresholds on validation data and keep the test set separate.

## 8. Proposed implementation stack

| Component | Technology |
|---|---|
| Streaming orchestration | Pipecat |
| ASR | NVIDIA NeMo / Nemotron |
| Backend | Python and FastAPI |
| Real-time transport | WebSocket or WebRTC |
| Clinical fact schema | Pydantic |
| Clinical extraction | RadGraph-inspired schema and structured LLM output |
| Rule engine | Python |
| Semantic verification | Locally deployed instruction model |
| Inference | vLLM |
| Session memory | In-memory state initially, Redis if needed |
| Report editor | React and TipTap |
| Experiment tracking | MLflow |

Use visual alerts and audio replay for the first prototype. Defer speech synthesis, conversational responses and multi-speaker diarization until the core verification hypothesis has been tested.

## 9. Six-week experimentation roadmap

| Phase | Objective | Deliverable |
|---|---|---|
| Week 1 | Dataset access and benchmark preparation | EGD-CXR replay simulator and synthetic error generator |
| Week 2 | Streaming transcription | Nemotron versus Whisper benchmark |
| Week 3 | Clinical fact extraction | Incremental fact memory with revision history |
| Week 4 | Fact-checking | Rule-based and LLM-based detectors |
| Week 5 | Live interface | Interactive report editor with evidence-backed alerts |
| Week 6 | Evaluation | Baseline comparisons, latency and accuracy results |

The schedule assumes dataset access and sufficient GPU availability. Start with fictional test cases while access is pending.

The central result to establish is **when an error can reliably be detected during dictation**. The evaluation should show which evidence supports each alert, how often the system interrupts a correct or self-correcting statement, and whether earlier detection helps radiologists finish accurate reports.
# radvoice-agent
