"""Simulated LLM for the internal end-to-end evaluation.

It plays each agent's role from the prompt it receives, like a reasonable model would,
and it also makes DELIBERATE MISTAKES so the app's safeguards are tested:
  - screening pass 1 wrongly includes two off-topic papers and skips one record
  - one analysis returns a paraphrased (non-verbatim) quote
  - one gap is hallucinated with an invented quote
  - prior-attempt lists contain a paper id that does not exist
  - the report writer cites an excluded paper and a non-existent paper id
The app must catch every one of these. Anything else is delegated to the built-in mock.
"""
from __future__ import annotations

import json
import re

from core.mock_llm import mock_answer

RECORDS: dict[str, dict] = {}      # title -> corpus record (set by the harness)
EXCLUDED_IDS: list[int] = []
PARAPHRASED: list[str] = []       # filled by the harness after screening, used to inject a bad citation
LOG: dict[str, int] = {}


def _rec(title: str) -> dict | None:
    title = title.strip()
    if title in RECORDS:
        return RECORDS[title]
    for t, r in RECORDS.items():
        if t.startswith(title[:60]) or title.startswith(t[:60]):
            return r
    return None


def _bump(k: str) -> None:
    LOG[k] = LOG.get(k, 0) + 1


HEADINGS = re.compile(r"^(?:\d+\.\s*)?(?:Abstract|Introduction|Discussion|Conclusion|Results|Method)\s+")


def _sentences(text: str) -> list[str]:
    text = re.sub(r"\[page \d+\]", " ", text)
    text = re.sub(r"\s+", " ", text)
    out = []
    for s in re.split(r"(?<=[.!?])\s+", text):
        s = HEADINGS.sub("", s.strip())
        if " Abstract " in s:
            s = s.split(" Abstract ", 1)[1]
        if len(s) > 40:
            out.append(s)
    return out


def _pick(sents: list[str], words: tuple[str, ...], skip: set[str] = frozenset()) -> str:
    for s in sents:
        if s not in skip and any(w in s.lower() for w in words):
            return s
    return ""


def answer(system: str, prompt: str) -> str:
    s = system
    if "Research Planning Agent" in s:
        _bump("planning")
        return json.dumps({
            "research_questions": [
                "Which families of methods are used to detect fully AI-generated still images?",
                "How well do existing detectors generalize to generators not seen during training?",
                "How robust are detectors to compression, resizing and other real-world post-processing?",
                "Which datasets and benchmarks are used, and what do they leave out?"],
            "keywords": ["ai-generated image detection", "synthetic image detection", "diffusion models", "gan",
                         "generalization", "image forensics", "clip"],
            "queries": ["AI-generated image detection", "synthetic image detection diffusion generalization",
                        "fake image detector benchmark GAN diffusion"],
            "scope_note": "Detection of fully AI-generated still images; video, audio and text are out of scope.",
            "inclusion_criteria": [
                "Proposes or evaluates a method or dataset for detecting fully AI-generated (GAN or diffusion) still images",
                "Reports quantitative detection results or provides a benchmark for such detectors",
                "Published between 2019 and 2025"],
            "exclusion_criteria": [
                "Video or audio deepfake detection, including biological-signal video detectors",
                "Detection of AI-generated text",
                "Applications unrelated to synthetic image forensics, such as agriculture or medicine",
                "Image generation, super-resolution or segmentation methods that do not detect synthetic images",
                "Face presentation-attack (anti-spoofing) detection"],
        })

    if "Screening Agent" in s or "independent reviewer" in s or "senior reviewer" in s:
        mode = "pass1" if "Screening Agent" in s else ("pass2" if "independent reviewer" in s else "tiebreak")
        _bump("screen_" + mode)
        out = []
        recs = re.findall(r"^paper_id=(\d+) \| [^|]* \| (.+)$", prompt, re.M)
        for n, (pid, title) in enumerate(recs):
            r = _rec(title)
            relevant = bool(r and r["label"] == "relevant")
            if mode == "pass1" and r and r["key"] in ("fakecatcher", "aitext"):
                out.append({"paper_id": int(pid), "include": True, "reason": "Mentions detection of synthetic content (I1)."})
                continue
            if mode == "pass1" and r and r["key"] == "genimage":
                continue  # skipped record
            reason = ("Detects AI-generated still images (I1, I2)." if relevant else
                      "Different task or modality: " + ("video deepfakes (X1)" if r and "video" in r["abstract"].lower()
                                                        else "text detection (X2)" if r and "text" in r["title"].lower()
                                                        else "unrelated application or no synthetic-image detection (X3-X5)") + ".")
            out.append({"paper_id": int(pid), "include": relevant, "reason": reason})
        return json.dumps({"decisions": out})

    if "Paper Analysis Agent" in s:
        _bump("analysis")
        title = re.search(r"Paper: (.+) \(\d*\)", prompt)
        r = _rec(title.group(1)) if title else None
        ctx = prompt.split("Excerpts (with page numbers):", 1)[-1].split("\nReturn JSON", 1)[0]
        ptitle = title.group(1).strip() if title else ""
        sents = [x for x in _sentences(ctx) if not x.startswith(ptitle[:30])]
        used: set[str] = set()

        def field(words):
            q = _pick(sents, words, used)
            if q:
                used.add(q)
            short = re.sub(r"^(We (propose|present|introduce|study|show that|observe that|investigate( whether)?|detect)|Our)\s+", "", q)
            short = re.sub(r"^A (key )?limitation (of [^,]*? )?is (that )?", "", short)
            w = short.split(" ", 1)[0]
            if w[:1].isupper() and (w[1:] == "" or (w[1:].isalpha() and w[1:].islower())):
                short = short[:1].lower() + short[1:]
            return {"summary": short.rstrip(".")[:150] if q else "not stated", "quote": q or "not stated"}

        card = {"problem": field(("we study", "we show", "we observe", "we investigate", "we introduce", "we present")),
                "method": field(("we propose", "propose")),
                "dataset": field(("dataset", "benchmark", "trained on", "datasets")),
                "results": field(("accuracy", "precision", "generalize", "improves", "reaches", "achieves")),
                "limitations": field(("limitation", "drop", "does not", "not yet", "only partially", "relies", "requires",
                                      "slow", "weakened", "not evaluated", "not systematically", "low resolution", "must be extended")),
                "future_work": field(("future work",)),
                "metrics": "accuracy; average precision"}
        if LOG["analysis"] == 1:  # deliberate paraphrase on the first paper: must be marked unverified
            PARAPHRASED.append(title.group(1) if title else "")
            card["results"] = {"summary": "Diffusion images are harder to detect.",
                               "quote": "Our experiments clearly prove that diffusion images can never be detected reliably."}
        return json.dumps(card)

    if "Cross-Paper Comparison" in s:
        _bump("comparison")
        fams: dict[str, list[int]] = {}
        for pid, title in re.findall(r"^paper_id=(\d+) \| (.+?) \(\d*\) \|", prompt, re.M):
            r = _rec(title)
            fams.setdefault(r["family"] if r and r["family"] else "Other approaches", []).append(int(pid))
        tax = [{"category": f, "description": desc, "paper_ids": ids} for f, ids in fams.items()
               for desc in [{
                   "Spatial-artifact CNN detectors": "CNN classifiers that learn pixel-level generator artifacts; accurate on seen generators but sensitive to resizing.",
                   "Frequency-domain detectors": "Detectors that exploit spectral artifacts of up-sampling; weaker on diffusion images and after recompression.",
                   "Reconstruction-error detectors": "Detectors that compare an image with its reconstruction by a generative model; slow or tied to specific models.",
                   "Vision-language foundation-model detectors": "Detectors built on CLIP-like vision-language features (e.g. UnivFD, LASTED, Bi-LORA); better generalization at higher cost.",
                   "Benchmarks and datasets": "Datasets and protocols for training and evaluating detectors (e.g. GenImage, ImagiNet, CIFAKE).",
               }.get(f, "Other approaches.")]]
        ids = [int(x) for x in re.findall(r"^paper_id=(\d+)", prompt, re.M)]
        return json.dumps({
            "common_methods": ["CNN classifiers", "CLIP features", "frequency analysis"],
            "common_datasets": ["GenImage", "ProGAN training set"],
            "agreements": [f"detectors trained on one generator lose accuracy on unseen generators (paper_id={ids[0]}, paper_id={ids[-1]})"],
            "conflicts": ["frequency artifacts are reported as strong cues for GAN images but weak for diffusion images"],
            "trend": "The field is moving from generator-specific CNN detectors towards vision-language foundation-model detectors.",
            "taxonomy": tax})

    if "Gap Detection Agent" in s:
        _bump("gaps")
        by_name: dict[str, int] = {}
        for pid, title in re.findall(r"^paper_id=(\d+) \| (.+?) \|", prompt, re.M):
            r = _rec(title)
            if r and r.get("name"):
                by_name[r["key"]] = int(pid)
        ev = re.findall(r"^paper_id=(\d+) \[(limitations|future_work|results)\] (.+)$", prompt, re.M)

        def evidence(words, n=4):
            out = []
            for pid, _, q in ev:
                if any(w in q.lower() for w in words) and len(out) < n:
                    out.append({"paper_id": int(pid), "quote": q.strip()})
            return out

        def prior(*items):
            return [{"paper_id": by_name[k], "what_they_did": did, "what_remains": rem}
                    for k, did, rem in items if k in by_name] + [
                {"paper_id": 99999, "what_they_did": "invented", "what_remains": "invented"}]

        gaps = [
            {"title": "Generalization to unseen generator families",
             "description": "Detectors lose accuracy on generators that were not in their training data, so a detector trained today may fail on next year's models.",
             "type": "evaluation gap", "direction": "Train on few generator families and evaluate with a strict leave-generator-family-out protocol.",
             "evidence": evidence(("drop", "lose accuracy", "loses accuracy", "not seen", "generalize poorly")),
             "prior_attempts": prior(
                 ("lasted", "LASTED uses language-guided contrastive learning to improve generalization",
                  "it still depends on the generator families present in training and drops on unseen diffusion families"),
                 ("univfd", "UnivFD uses frozen CLIP features with a linear probe",
                  "it depends on the real and fake images used to build the feature space"),
                 ("bilora", "Bi-LORA casts detection as captioning with a LoRA-tuned vision-language model",
                  "it was not evaluated on a leave-family-out protocol and is costly at inference")),
             "novelty": "A study that measures generalization with a leave-generator-family-out protocol across GAN, diffusion and autoregressive models, which LASTED, UnivFD and Bi-LORA do not report.",
             "justification": "Reported as a limitation by several independent studies across method families."},
            {"title": "Robustness to compression, resizing and social-media sharing",
             "description": "Most detectors are evaluated on pristine images, while real images are resized and recompressed when shared.",
             "type": "evaluation gap", "direction": "Evaluate detectors under realistic sharing pipelines and train with matched augmentations.",
             "evidence": evidence(("compression", "resiz", "social media", "sharing")),
             "prior_attempts": prior(
                 ("imaginet", "ImagiNet provides a multi-content dataset with contrastive training",
                  "robustness to social-media compression and resizing is only partially evaluated"),
                 ("lasted", "LASTED improves cross-generator accuracy",
                  "its robustness to compression and resizing is not systematically evaluated"),
                 ("npr", "NPR models neighbouring-pixel up-sampling artifacts",
                  "those artifacts are weakened by resizing")),
             "novelty": "A benchmark and training scheme that tie detection accuracy to concrete sharing pipelines, which ImagiNet and LASTED only partially evaluate.",
             "justification": "Stated in limitations and future work of multiple papers."},
            {"title": "Explainable, region-level detection",
             "description": "Detectors output a single real or fake label and rarely show which regions are synthetic, which limits trust in forensic use.",
             "type": "untested method", "direction": "Add region-level explanations and validate them against ground-truth manipulation masks.",
             "evidence": evidence(("explain", "region")),
             "prior_attempts": prior(
                 ("cifake", "CIFAKE adds Grad-CAM explanations to a CNN classifier",
                  "explanations are not validated against ground-truth regions and images are low resolution"),
                 ("univfd", "UnivFD gives strong image-level detection", "it does not explain which regions are synthetic")),
             "novelty": "Explanations that are quantitatively validated against masks, not only visualised.",
             "justification": "Raised as a limitation and as future work."},
            {"title": "Cost of vision-language detectors",
             "description": "The most general detectors rely on large vision-language models or diffusion inversion, which is slow and expensive.",
             "type": "scalability", "direction": "Distil vision-language detectors into compact models and report accuracy per unit of compute.",
             "evidence": evidence(("inference cost", "slow", "requires a full")),
             "prior_attempts": prior(
                 ("bilora", "Bi-LORA reaches high accuracy with a large vision-language model", "inference cost is high"),
                 ("dire", "DIRE uses diffusion reconstruction error", "it needs full diffusion inversion, which is slow")),
             "novelty": "A compute-aware comparison and a distilled detector that keeps most of the generalization at a fraction of the cost.",
             "justification": "Reported by papers in two different method families."},
            {"title": "Quantum detectors for synthetic images",
             "description": "Hallucinated gap that no paper supports.", "type": "other", "direction": "n/a",
             "evidence": [{"paper_id": by_name.get("lasted", 1), "quote": "Quantum computing will make synthetic image detection trivial in all settings."}],
             "prior_attempts": [], "novelty": "none", "justification": "none"},
        ]
        return json.dumps({"gaps": gaps})

    if "IEEE Paper Writer" in s:
        _bump("writer")
        facts = re.findall(r"^(\d+): (.+?) \((\d+)\)\.", prompt, re.M)
        ids = {(_rec(t) or {}).get("key"): int(i) for i, t, _ in facts}
        c = lambda *keys: ", ".join(f"[{ids[k]}]" for k in keys if k in ids) or "[1]"
        stats = re.search(r"invent others: (.+)", prompt)
        bad = f"[{EXCLUDED_IDS[0]}]" if EXCLUDED_IDS else ""
        n_intro = int(re.search(r'"introduction": \["(\d+) paragraphs', prompt).group(1))
        intro = [
            "Photorealistic images produced by generative adversarial networks and diffusion models are now easy to create, "
            f"and detectors are needed for journalism, forensics and content moderation {c('cnnspot', 'corvi')}.",
            "Early detectors learned generator-specific artifacts in the pixel or frequency domain "
            f"{c('cnnspot', 'frank', 'npr')}, while recent work builds on vision-language foundation models {c('univfd', 'lasted', 'bilora')}. "
            f"Deepfake video detectors based on biological signals {bad} address a different task.",
            f"Benchmarks such as GenImage and ImagiNet {c('genimage', 'imaginet')} show that accuracy still drops on unseen generators "
            f"and degraded images [99999].",
            "Existing surveys describe individual detectors but do not compare them under a common, reproducible protocol, "
            "nor do they state precisely what the newest methods leave unsolved; this review addresses that gap.",
        ]
        return json.dumps({
            "title": "Generalizable Detection of AI-Generated Images: A Systematic Literature Review",
            "abstract": ("AI-generated images from GANs and diffusion models challenge visual forensics. This systematic literature "
                         "review follows a PRISMA-style protocol: " + (stats.group(1) if stats else "") + " The studies are organised "
                         "into a taxonomy of spatial-artifact, frequency, reconstruction and vision-language detectors and benchmarks. "
                         "We find four evidence-backed gaps: generalization to unseen generator families, robustness to real-world "
                         "post-processing, region-level explainability and the cost of vision-language detectors, and propose an "
                         "evaluation protocol as a research agenda."),
            "index_terms": ["ai-generated images", "synthetic image detection", "image forensics", "systematic review",
                            "diffusion models"],
            "introduction": intro[:max(n_intro, 2)],
            "discussion": [
                f"The taxonomy shows a clear shift from generator-specific detectors {c('cnnspot', 'frank')} to foundation-model "
                f"detectors {c('univfd', 'lasted', 'bilora')}, which generalize better but cost more at inference.",
                "Generalization and robustness are linked: a detector that relies on fragile high-frequency cues fails both on new "
                f"generators and after recompression {c('npr', 'imaginet')}."],
            "conclusion": ["This review mapped detectors for AI-generated images into five families and identified four gaps "
                           "backed by verified evidence, with an evaluation protocol for future work."],
        })

    if "Feasibility Agent" in s:
        _bump("feasibility")
        items = []
        for gid, title in re.findall(r"gap_id=(\d+) \| ([^|]+) \|", prompt):
            t = title.lower()
            score = {"generalization": (25, 15, 15, "practical"), "robustness": (25, 20, 15, "practical"),
                     "explainable": (15, 15, 15, "practical"), "cost": (20, 10, 15, "practical")}
            key = next((k for k in score if k in t), None)
            mp, cp, nc, nat = score.get(key, (5, 5, 5, "theoretical"))
            items.append({"gap_id": int(gid), "method_proven": mp, "compute": cp, "no_conflict": nc, "nature": nat,
                          "reasons": ["related methods exist in the evidence" if mp >= 20 else "only partial evidence",
                                      "trainable on a free cloud GPU" if cp >= 15 else "large models needed",
                                      "no contradicting evidence"]})
        return json.dumps({"items": items})

    if "Solution Advisor" in s and "Not feasible right now" not in prompt:
        _bump("solution")
        blocks = re.findall(r"\[paper_id=(\d+) \| page=\d+ \| [^\]]*\]\n(.*?)(?=\n\n\[paper_id=|\Z)", prompt, re.S)
        steps, seen = [], set()
        plan = ["Reproduce the strongest vision-language baseline and a spatial-artifact baseline on a common split",
                "Define test conditions that match the gap (unseen generator families, or resizing and recompression)",
                "Train the detector with augmentations that match those conditions",
                "Measure accuracy and average precision per condition, against the baselines",
                "Analyse failure cases to see which cues the detector relies on"]
        for pid, text in blocks:
            sents = _sentences(text)
            if not sents or pid in seen or len(steps) >= len(plan):
                continue
            seen.add(pid)
            steps.append({"step": plan[len(steps)], "why": "motivated by the cited finding", "paper_id": int(pid), "quote": sents[0]})
        gap = (re.search(r"Research gap: (.+)", prompt).group(1) if "Research gap:" in prompt else "this gap").strip()
        return json.dumps({
            "summary": f"To address the gap '{gap}', build on the strongest existing detectors and evaluate them under a protocol "
                       "that targets exactly the conditions where the reviewed studies report failures.",
            "steps": steps, "suggested_method": "CLIP-feature detector with augmentation", "suggested_dataset": "GenImage, ImagiNet",
            "evaluation": "accuracy and average precision per unseen generator family",
            "must_prove_first": ["that frozen vision-language features keep their advantage on generator families released after the training data",
                                 "that the leave-family-out split is not leaked through shared real images"],
            "unproven_ideas": ["combine frequency and vision-language features"], "risks": ["new generators may remove current cues"]})

    return mock_answer(system, prompt)
