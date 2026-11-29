# Learning science notes for the "build it yourself" course

Date of research: 2026-11-29. Scope: a three-part course (tensor library, hand-derived RNN, tensor autodiff) for a strong software engineer who is new to tensor internals and autodiff, working alone and self-paced.

## How to read the labels

Every claim carries one of three labels.

- **[V] verified**: I opened the source itself (paper, publisher page, author's own page) in this session and read the passage.
- **[S] secondary**: I read the claim in an abstract quoted by a search result, a citing paper, a database record, or a summary. The number or wording has not been checked against the full text.
- **[U] UNVERIFIED**: stated from background knowledge, not checked in this session. Treat as a lead, not a fact.

Several publishers refused automated access in this session (Springer, Nature, PubMed, PMC, Taylor and Francis, ScienceDirect, CACM, Medium). Many well-known papers are therefore marked [S] even though the finding is standard. Evidence strength is given as: meta-analysis, replicated experiments, single studies, experience report, or opinion.

One point holds across all nine questions. Almost all controlled evidence comes from school and undergraduate learners, short interventions, and domains such as algebra, statistics, physics, and introductory programming. Nothing I found tests a multi-week cumulative build with experienced engineers working alone. Every rule at the end is an extrapolation, and the notes say how far.

---

## 1. Does building it yourself teach better?

### 1.1 The direct question has no controlled answer

I found no controlled study comparing "build a system from scratch" with a well-guided alternative (for example reading and tracing a reference implementation, then doing targeted exercises) on understanding or transfer, for any audience. The newest and most relevant paper, TinyTorch, says so about itself: "Empirical validation of learning outcomes remains future work", and its effectiveness "requires empirical validation through controlled classroom studies" [V] (Reddi, 2026, arXiv:2601.19107, https://arxiv.org/abs/2601.19107). Strength of the claim "building teaches better": expert opinion and experience reports.

### 1.2 The critique of minimal guidance

- Kirschner, Sweller, Clark (2006), "Why Minimal Guidance During Instruction Does Not Work", Educational Psychologist 41(2), 75-86, DOI 10.1207/s15326985ep4102_1. Bibliographic record [V] via Crossref. Claims [S] (Andy Matuschak's reading notes, https://notes.andymatuschak.org/zUiDqjKiS3udc3wcvcFbcpc): working memory is limited; novices who must search for solutions carry a heavy load and learn less than novices shown what to do; how experts work in a field does not dictate how to teach it. The stated boundary condition: the advantage of guidance recedes when learners have enough prior knowledge to guide themselves.
- Replies in Educational Psychologist 42(2), 2007 [S]: Hmelo-Silver, Duncan, Chinn (pp. 99-107) and Schmidt, Loyens, van Gog, Paas (pp. 91-97) argue that problem-based and inquiry learning are heavily scaffolded and were wrongly lumped with unguided discovery; Kuhn (pp. 109-113) argues the question is what to learn. Sweller, Kirschner, Clark (pp. 115-121) reply that the commentators agree guidance matters and that the case should rest on randomized experiments.
- What both sides accept: unguided discovery is poor for novices; the dispute is about how much scaffolding and when. Strength: the underlying worked-example and guidance effects are replicated experiments and meta-analyses (section 2); the 2006 paper itself is a review and argument.
- Implication here. "Build it yourself" is not the same as "minimally guided". A build with a specification, a worked example, tests, hints, and an editorial is guided construction. The critique applies to lessons that hand over a blank file and a vague goal on material the learner has no schema for.

### 1.3 The generation effect

- Bertsch, Pesta, Wiscott, McDaniel (2007), Memory and Cognition 35, 201-210: 86 studies, 445 effect sizes, generating beats reading by d = 0.40 [S] (https://pubmed.ncbi.nlm.nih.gov/17645161/, abstract via search).
- McCurdy, Viechtbauer, Sklenar, Frankenstein, Leshikar (2020), Psychonomic Bulletin and Review, DOI 10.3758/s13423-020-01762-3: 126 articles, 310 experiments; the effect is moderated by how constrained the generation task is [S].
- Boundary: these are mostly memory studies with words and simple items, and the outcome is recall. For complex, high element-interactivity material, generation can hurt learners with low prior knowledge and help those with more (Chen, Kalyuga, Sweller, 2015-2016) [U].
- Strength: meta-analysis for simple materials; single studies for complex materials.

### 1.4 The illusion of explanatory depth

- Rozenblit and Keil (2002), Cognitive Science 26, 521-562: people rate their understanding of devices and mechanisms highly, and the rating drops after they must write a step-by-step causal explanation. The drop is strong for causal mechanisms and weak or absent for facts, procedures, and narratives [S] (described in Mills and Keil 2004 and later papers; https://pmc.ncbi.nlm.nih.gov/articles/PMC3062901).
- What breaks it: being made to produce the mechanism in detail. The drop in self-rated understanding replicates [S]. The downstream claim that explaining also moderates attitudes (Fernbach, Rogers, Fox, Sloman 2013, Psychological Science, DOI 10.1177/0956797612464058) has failed preregistered replication [S] (Crawford and Ruscio 2021; FORRT replication atlas). Use only the first finding.
- Relevance: tensors and autograd are exactly "devices I use daily and believe I understand". Building one is a forced mechanistic explanation checked by a judge, which is the manipulation that exposes the gap. This is the best evidence-based argument for the course's premise, but note it shows that building reveals gaps, not that building is the most efficient way to fill them. Strength: replicated experiments for the illusion; inference for the application.

### 1.5 Constructionism and project-based learning

- Papert's constructionism rests on theory and case studies, not controlled comparisons [U]. Meta-analyses of project-based learning report positive average effects on achievement with high heterogeneity and many weak designs (for example Chen and Yang 2019, Educational Research Review) [U]. I did not verify these in this session.
- Strength: mixed; weak designs. Do not cite constructionism as evidence that the format works.

### 1.6 Feynman's sentence

- A photograph titled "Richard Feynman's blackboard at time of his death", dated 1988, is held by the Caltech Archives, Caltech Images Collection, identifier 1.10-29 [V] (https://digital.archives.caltech.edu/collections/Images/1.10-29/). The archive record does not transcribe the board.
- The wording "What I cannot create, I do not understand", with a second line "Know how to solve every problem that has been solved", is the reading of that photograph given by many secondary sources [S] (for example https://www.scientificamerican.com/blog/oscillator/feynman-on-biology/ and https://blogs.library.mcgill.ca/schulich/know-how/). I could not view the image itself.
- It is a private note on a blackboard, not a published statement and not a claim about teaching. Quote it as "written on his blackboard at the time of his death in February 1988 (Caltech Archives photo 1.10-29)". It is an epigraph, not evidence.

---

## 2. How much guidance, and when?

### 2.1 Worked examples and fading

- Worked examples beat problem solving for novices. Barbieri, Miller-Cotto, Clerjuste, Chawla (2023), Educational Psychology Review, DOI 10.1007/s10648-023-09745-1: g = 0.48 on mathematics performance across 43 studies, mostly middle and high school [S]. In that analysis, pairing examples with self-explanation prompts was associated with smaller effects than examples alone, and correct-only examples did better than incorrect or mixed sets [S]. This conflicts in part with the self-explanation meta-analysis in section 4.4, so prompts are not automatically additive.
- Fading. Renkl, Atkinson, Maier, Staley (2002), Journal of Experimental Education 70, 293-315; Atkinson, Renkl, Merrill (2003), Journal of Educational Psychology 95, 774-783; Renkl and Atkinson (2003), Educational Psychologist 38, 15-22: remove worked steps one at a time until the learner solves the whole problem. Fading produced better near transfer than example-problem pairs; removing the last step first (backward fading) did at least as well as forward fading; adding a prompt to name the principle behind each faded step improved far transfer [S].
- Strength: meta-analysis for worked examples with novices; replicated experiments (one research group, probability and statistics) for fading.

### 2.2 Expertise reversal

- Kalyuga, Ayres, Chandler, Sweller (2003), Educational Psychologist 38, 23-31; Kalyuga (2007), Educational Psychology Review 19, 509-539, DOI 10.1007/s10648-007-9054-3: guidance that helps novices becomes redundant or harmful for learners who already hold the schema [S].
- Tetzlaff, Simonsmeier, Peters, Brod (2025), "A cornerstone of adaptivity: A meta-analysis of the expertise reversal effect", Learning and Instruction 98, 102142, DOI 10.1016/j.learninstruc.2025.102142: 60 studies, 176 effect sizes, about 5,900 participants. The effect is robust; it is stronger in higher education than in school; giving novices help has a larger effect than withholding help from experts [S] (https://www.learningandthebrain.com/blog/one-size-doesnt-fit-all-teaching-experts-and-novices/). I could not open the paper for the pooled values.
- Key boundary for this course. Expertise is domain-specific. A senior engineer is an expert in Python, decomposition, testing, and debugging, and a novice in stride arithmetic, broadcasting rules, and vector-Jacobian products. The asymmetry in Tetzlaff et al. says the costlier mistake is under-supporting the parts where the learner is a novice. Strength: meta-analysis; the mapping onto "expert programmer, domain novice" is inference.

### 2.3 Productive failure and problem-solving-first

- Sinha and Kapur (2021), "When Problem Solving Followed by Instruction Works: Evidence for Productive Failure", Review of Educational Research 91(5), 761-798, DOI 10.3102/00346543211019105: 53 studies, 166 comparisons; problem solving before instruction beats instruction before problem solving by g = 0.36 [0.20, 0.51] on conceptual knowledge and transfer; g = 0.37 to 0.58 when the design follows productive-failure principles; a bias-corrected estimate of 0.87; the effect reverses for grades 2-5 and for domain-general skills [S] (abstract via search).
- Sinha and Kapur (2021), "From problem-solving to sensemaking: a comparative meta-analysis of preparatory approaches for future learning": problem solving first was not better than scaffolded problem solving first (g = -0.08, not significant) [S] (https://www.research-collection.ethz.ch/handle/20.500.11850/492056).
- Loibl, Roll, Rummel (2017), Educational Psychology Review 29, 693-715, DOI 10.1007/s10648-016-9379-x: proposed mechanisms are activating prior knowledge, becoming aware of a specific gap, and noticing deep features; the benefit depends on instruction afterward that builds on typical learner attempts, and it shows on conceptual knowledge, not on procedural skill [S].
- Design conditions from Kapur (2016, Educational Psychologist 51, 289-299; Kapur and Bielaczyc 2012): the problem must be within reach of prior knowledge, admit several approaches, challenge without frustrating, and be followed by consolidation that compares the learner's attempts with the canonical solution [S].
- Counter-position: Ashman, Kalyuga, Sweller (2020) report that for high element-interactivity content, explicit instruction first was better [U]; I could not find the paper in this session.
- Related: Schwartz and Bransford (1998), "A Time for Telling", Cognition and Instruction 16, 475-522; Schwartz and Martin (2004), Cognition and Instruction 22, 129-184. Analyzing contrasting cases before a lecture prepared students to learn from the lecture; the benefit showed mainly when the test included a new resource to learn from [S].
- Strength: meta-analysis, moderate effect, with a known dispute about controls. No studies with adult professionals working alone. In every study a teacher or text delivers the consolidation.

### 2.4 Desirable difficulties

- Bjork's term covers spacing, interleaving, retrieval, and variation: conditions that slow performance during practice and improve retention and transfer [S]. Bjork's own boundary: a difficulty is desirable only when the learner can overcome it with the knowledge they have; otherwise it is just a difficulty [U]. Evidence for each component is in section 6.

### 2.5 What this implies for this learner

1. Give explicit instruction and a worked example for every new domain mechanism (stride arithmetic, contiguity, broadcasting alignment, the vector-Jacobian product of each operation). Novice-side evidence applies.
2. Give no scaffolding for general programming. Subgoal comments that restate obvious code structure, Parsons-style ordering, and fill-in-the-blank syntax are redundant for this learner. Expert-side evidence applies.
3. Put a short attempt before the telling for conceptual ideas only ("how could transpose cost nothing?", "what must the backward function of a broadcasted add do with the extra axes?"). The app's predict-then-reveal check is the right vehicle. The reveal or editorial has to do the consolidation job, because there is no teacher.
4. Do not use failure-first for procedural detail or for long tasks. The evidence does not support it there.

---

## 3. Cognitive load in a long cumulative build

### 3.1 Whole-task practice with part-task support (4C/ID)

- van Merriënboer's four-component model: learn on whole, meaningful tasks ordered simple to complex; support fades within each class of task; give supportive information before a task class and procedural information just in time; add part-task practice only for routines that must become automatic [S].
- Costa, Miranda, Melo (2022), Learning Environments Research 25, 445-463, DOI 10.1007/s10984-021-09373-y: meta-analysis, d = 0.79 on performance, with larger effects in higher education [S]. Comparison conditions vary and many studies are small.
- Fit to this course: each part is a sequence of whole tasks of growing complexity (a tensor that stores and indexes, then views, then broadcasting). The primer is supportive information. The Toolkit section is just-in-time procedural information. Short drills on stride arithmetic or shape algebra are part-task practice. Strength: meta-analysis of mixed quality; the mapping is inference.

### 3.2 Completion problems and skeletons vs a blank file

- van Merriënboer (1990), Journal of Educational Computing Research 6(3), 265-285: high school students who completed partial programs did better on program construction and dropped out less than students who wrote programs from scratch; completion did not improve program interpretation [S] (https://research.utwente.nl/en/publications/strategies-for-programming-instruction-in-high-school-program-com/). van Merriënboer and de Croock (1992) found similar results with undergraduates [S].
- Boundary: novices. For experienced programmers there is no direct study. Expertise reversal predicts that a skeleton fixing signatures and data layout is useful (it removes design search that is not the learning goal), and that pre-written bodies with blanks are redundant.
- For a cumulative library there is a second argument that is engineering, not learning science: the judge needs stable interfaces. Fixing signatures is required anyway; the learning-relevant choice is how much of the body to give. Strength: single studies with novices; inference for experts.

### 3.3 Subgoal labels

- Catrambone (1998), Journal of Experimental Psychology: General 127, 355-376: worked examples whose steps are grouped under labels naming the subgoal led to better transfer to novel problems [U for details].
- Margulieux, Morrison, Decker (2020), International Journal of STEM Education 7:19, DOI 10.1186/s40594-020-00222-7: quasi-experiment across sections of an introductory programming course, 265 students, half taught with subgoal-labeled worked examples [S]. Reported results: better quiz performance and fewer withdrawals and failures in the subgoal group, with no reliable difference on exams [U for the result details; I could open only the abstract through search].
- Morrison, Margulieux, Guzdial (2015, ICER): subgoal labels given or generated by the learner both helped novices on some measures [U].
- Boundary: all novice programmers. For this learner the useful labels are the domain ones ("compute the output shape", "compute the new strides", "check contiguity", "un-broadcast the gradient"), placed in the worked example and the editorial. Labels in the starter code should fade fast, which matches the house rule in docs/PROBLEM_AUTHORING.md section 8 [V]. Strength: replicated experiments with novices.

### 3.4 Advance organizers and the map

- Meta-analyses of advance organizers (Luiten, Ames, Ackerson 1980) report small positive effects on learning and retention [U]. The house style already has a "map" figure that shows where a problem's piece sits in the whole [V]. For a cumulative build, a map with the current piece highlighted is a cheap way to keep the whole in view. Strength: old meta-analysis, small effect; cheap enough to do anyway.

### 3.5 Parsons problems

- Ericson et al. (2022), "Parsons Problems and Beyond: Systematic Literature Review and Empirical Study Designs", ITiCSE Working Group Reports, DOI 10.1145/3571785.3574127. The abstract frames Parsons problems as "a simpler alternative to writing code" because "the difficulty of writing code from a blank page can overwhelm many novices" [V] (abstract read from the PDF).
- Reported findings in that literature: novices solve them faster than writing equivalent code with similar learning gains [S].
- For experts: I found no study. The stated purpose (removing syntax and blank-page load for novices) does not apply to this learner. Verdict: no evidence for use here, and a theoretical reason against. Strength for novices: several experiments; for experts: none.

### 3.6 The growing codebase

- I found no study of load management in a learner-owned codebase that grows over weeks. From cognitive load theory, code written weeks ago that must be re-read to do today's lesson is extraneous load unless re-reading it is the point. Experience reports say the same thing in practice: TinyTorch adds gradient support to the existing Tensor in a later module so early modules stay small ("progressive disclosure") [V]; nand2tetris gives each project a design document, an API, an executable solution, and a test script [V] (course syllabus hosted on nand2tetris.org).
- Strength: theory plus experience reports.

---

## 4. Mental models of a machine

### 4.1 Notional machines

- du Boulay (1986) introduced the notional machine: the idealized model of the computer implied by the language's constructs. Sorva (2013), "Notional machines and introductory programming education", ACM TOCE 13(2), article 8, DOI 10.1145/2483710.2483713: many novice difficulties are wrong or missing models of runtime behavior, and the model should be taught explicitly rather than left to be inferred [S].
- Application: the tensor library has its own notional machine (one flat buffer; a view is a tuple of offset, shape, strides; an element's address is offset plus the dot product of index and strides). Autodiff has another (a graph of nodes, each holding inputs and a backward function; a reverse topological walk that accumulates gradients). State each machine explicitly in the primer and reuse the same picture every time. Strength: review and theory; the application is inference.

### 4.2 Tracing and predicting

- Lopez, Whalley, Robbins, Lister (2008, ICER) and related work: among novices, tracing skill predicts code-writing skill [U].
- Xie et al. (2019), "A theory of instruction for introductory programming skills", Computer Science Education 29(2-3), 205-253, DOI 10.1080/08993408.2019.1565235: teaching tracing before writing, in an exploratory study, improved practice completion and post-test understanding [S].
- PRIMM (Predict, Run, Investigate, Modify, Make): Sentance, Waite, Kallia (2019), Computer Science Education 29, 136-176: a quasi-experimental school study in which PRIMM classes scored better on a post-test [U].
- Predict-observe-explain comes from science education (White and Gunstone 1992) [U]. Related controlled evidence: prequestions and pretests. St. Hilaire, Chan, Ahn (2024), Psychonomic Bulletin and Review 31, 411-441: guessing answers before study helps memory for the questioned content (g = 0.54, k = 97) and has almost no effect on other content [S]. Brod (2021), Psychonomic Bulletin and Review, DOI 10.3758/s13423-021-01904-1, argues prediction is a learning strategy in its own right [S].
- Implication: a prediction check helps for the exact thing predicted. Aim each check at the misconception most likely to cause a bug in this lesson. Strength: meta-analysis for prequestions with simple material; single studies for tracing-first with novice programmers; none with experts.

### 4.3 Visualization

- Hundhausen, Douglas, Stasko (2002), "A Meta-Study of Algorithm Visualization Effectiveness", Journal of Visual Languages and Computing 13(3), 259-290, DOI 10.1006/jvlc.2002.0237 (record [V] via Crossref). Finding: across 24 experiments, how learners used the visualization mattered more than what it showed; studies where learners actively did something were far more likely to find a benefit than studies where they watched [S].
- Naps et al. (2002), "Exploring the role of visualization and engagement in computer science education", ITiCSE working group report, DOI 10.1145/960568.782998: visualization "is of little educational value unless it engages learners in an active learning activity" [S]. The engagement levels (no viewing, viewing, responding, changing, constructing, presenting) are [U].
- Sorva, Karavirta, Malmi (2013), ACM TOCE 13(4), DOI 10.1145/2490822: evaluations broadly support program visualization, but the research is not sufficient for fine conclusions about which engagement level is best [S].
- Implication for the stride and reshape visualizer: have the learner predict what it will show, or set its inputs to hit a target (for example "find a permute after which reshape must copy"), instead of only stepping through. Strength: a 2002 meta-study using vote counting (old method), supported by later reviews; novices.

### 4.4 Self-explanation

- Chi, Bassok, Lewis, Reimann, Glaser (1989) and Chi, de Leeuw, Chiu, LaVancher (1994): learners who explain each step to themselves learn more, and prompting them to do so works [U].
- Bisra, Liu, Nesbit, Salimi, Winne (2018), "Inducing Self-Explanation: a Meta-Analysis", Educational Psychology Review, DOI 10.1007/s10648-018-9434-x: 69 effect sizes from 64 reports; overall g = .55 [V] (abstract read from the PDF).
- Tension: Barbieri et al. (2023) found prompts added to worked examples in mathematics were associated with smaller effects [S]. A reasonable reading is that prompts cost time and attention and pay off when they target the principle (as in Atkinson, Renkl, Merrill 2003), not when they ask the learner to restate the step.
- Strength: meta-analysis, moderate effect, with a conflicting moderator result.

### 4.5 Multiple representations and concreteness fading

- Ainsworth (2006), "DeFT", Learning and Instruction 16, 183-198, DOI 10.1016/j.learninstruc.2006.03.001: several representations help only when the learner can relate them; translating between them is a load in itself and needs explicit support [S]. Rau (2017), Educational Psychology Review, DOI 10.1007/s10648-016-9365-3, reaches a similar conclusion for multiple visual representations [S].
- Concreteness fading (Fyfe, McNeil, Son, Goldstone 2014, Educational Psychology Review 26, 9-25): start concrete, then move to abstract, with the link made explicit; several experiments favor the concrete-to-abstract order [U].
- For strides: show one small tensor as (a) the flat buffer drawn as cells, (b) the offset-plus-dot-product arithmetic for one element, (c) the code, with the same numbers in all three, and ask the learner to carry a value from one to the next. Strength: conceptual framework plus experiments, mostly school mathematics and science.

---

## 5. Feedback from tests

### 5.1 Information content is what matters

- Wisniewski, Zierer, Hattie (2020), "The Power of Feedback Revisited", Frontiers in Psychology 10:3087, DOI 10.3389/fpsyg.2019.03087: 435 studies, 994 effect sizes; overall d = 0.48; by type, reinforcement or punishment d = 0.24, corrective d = 0.46, high-information d = 0.99; cognitive outcomes d = 0.51 vs motivational d = 0.33. "Feedback is more effective the more information it contains." [V] (https://www.frontiersin.org/articles/10.3389/fpsyg.2019.03087/full, Table 3).
- Caveats: very heterogeneous; the feedback-type subgroups cover 319 of the 994 effects; mostly school and university.
- Keuning, Jeuring, Heeren (2018), ACM TOCE 19(1), DOI 10.1145/3231711: review of 101 programming feedback tools; most say what is wrong, and few help the learner take the next step [S].
- Implication: "expected X, got Y" is corrective feedback. A message that also names the invariant that broke ("strides (4, 1) describe a row-major layout, but this view was transposed, so element [0, 1] is at offset 3, not 1") moves toward the high-information end. Strength: meta-analysis.

### 5.2 Immediate vs delayed

- Classic syntheses (Kulik and Kulik 1988; Shute 2008, Review of Educational Research 78, 153-189) conclude that immediate feedback is better for procedural skill and in applied settings, and that delay sometimes helps in lab list-learning [U]. For code, immediate test feedback is the norm, and I found nothing that argues for delaying it. The risk is not the speed but what the learner does with it (next item).

### 5.3 Trial and error against the tests

- Baniassad, Zamprogno, Hall, Holmes (2021), "STOP THE (AUTOGRADER) INSANITY: Regression Penalties to Deter Autograder Overreliance", SIGCSE '21, DOI 10.1145/3408877.3432430. Third-year software engineering course, 326 students. Students "rely on the autograder in place of careful thought"; "they are learning the grader, not learning the concepts". A penalty for grade regressions cut autograder submissions by roughly half (48%) with only a slight drop in median grade; students said they tested their own code more [V] (abstract and pages 1-2 read).
- Lawrence, Foss, Urazova (2023), ACM TOCE, DOI 10.1145/3591210: students randomly assigned on a midterm to a submission cap or to regression penalties; both reduced trial-and-error and rapid resubmission by up to 85%; students preferred caps [S].
- Baker, Corbett, Koedinger, Wagner (2004, CHI) and Aleven and Koedinger (2000): in tutoring systems, clicking through hints to the bottom-out answer and guessing systematically are associated with less learning [S]. Whether bottom-out hints read carefully can serve as worked examples is contested [S].
- Important for this app: those studies are graded courses. The owner's rule is zero effort on preventing or detecting cheating, so penalties and caps are out. What transfers is the mechanism: when running the judge is cheaper than thinking, people run the judge. The alternatives that involve no policing are to make the thinking step cheap and attractive (a prediction before the first run; a scratchpad that shows internal state) and to make feedback informative enough that it teaches. Strength: single quasi-experiments and one randomized comparison; correlational for the tutoring work.

### 5.4 Learner-written tests and checkers

- Wrenn and Krishnamurthi (2019), "Executable Examples for Programming Problem Comprehension", ICER '19, 131-139, DOI 10.1145/3291279.3339416: students who write tests and code from the same misreading pass their own tests, so tests alone do not check understanding of the problem; having students write input-output examples that are checked against correct and deliberately wrong implementations, before coding, had positive to neutral effects and no observed harm [S].
- Test-driven learning (Janzen and Saiedian 2006, SIGCSE) is a proposal with small studies [S]. Edwards and Shams found that students graded on coverage wrote few and uninformative tests; another study found ready-made tests gave better results than student-written ones for novices [S]. Evidence that writing your own tests improves learning is weak and mixed.
- The gradient checker is a different thing from "write some tests". It is an oracle the learner builds, whose correctness can itself be judged (does it accept a correct backward function and reject each of several planted wrong ones?). That is the Examplar design applied to numerics. I found no study of gradient checking as a teaching device. Strength: single studies for Examplar; opinion for the gradient checker.

---

## 6. Retention and transfer

### 6.1 Retrieval and spacing

- Dunlosky, Rawson, Marsh, Nathan, Willingham (2013), Psychological Science in the Public Interest 14(1), 4-58: practice testing and distributed practice rated high utility; elaborative interrogation, self-explanation, and interleaving rated moderate; rereading and highlighting rated low [S].
- Rowland (2014), Psychological Bulletin 140, 1432-1463: testing vs restudy g = 0.50; retrieval that fails and gets no feedback gives little benefit [S]. Adesope, Trevisan, Sundararajan (2017), Review of Educational Research 87, 659-701: 118 articles, 272 effects, practice testing beats restudy and other comparisons [S].
- Latimier, Peyre, Ramus (2021), Educational Psychology Review, DOI 10.1007/s10648-020-09572-8: 29 studies, spaced retrieval beats massed retrieval, g = 0.74 [S].
- Boundary: mostly facts and simple procedures; fewer studies on complex skills. Strength: several meta-analyses.

### 6.2 Interleaving

- Brunmair and Richter (2019), Psychological Bulletin 145, 1029-1052: 59 studies, overall g = 0.42; large for visually similar categories, small for mathematics, and negative for expository text and words [S]. Interleaving helps discrimination between easily confused things. Candidates here: reshape vs permute vs expand; view vs copy; sum-reduce vs broadcast in the backward pass. Strength: meta-analysis with strong moderators.

### 6.3 Cumulative reuse is not retrieval

- A cumulative build re-exposes earlier work, but calling `x.permute(...)` in lesson 30 does not retrieve how permute rewrites strides. Reuse of an API practices the API. No study addresses this directly; it follows from the retrieval literature, where the benefit is for what is actually recalled. Spaced reviews should therefore ask for the mechanism (predict the strides, re-derive the backward function, find the bug in a broken version), not for re-reading solved code. Strength: inference.

### 6.4 Comparing cases

- Alfieri, Nokes-Malach, Schunn (2013), "Learning Through Case Comparisons: A Meta-Analytic Review", Educational Psychologist 48(2), 87-113, DOI 10.1080/00461520.2013.775712: 57 experiments, 336 tests; comparing cases beats studying them one at a time, with an effect of about d = 0.50 (one secondary source says 0.60; I could not open the article). Effects were larger when learners were asked to find similarities and when the principle was given after the comparison [S].
- Gentner, Loewenstein, Thompson (2003), Journal of Educational Psychology 95, 393-408: comparing two cases produced much more transfer to a new situation than reading the same two cases separately; in companion studies, separate reading was no better than no training [S].
- The house style already asks for a "compact contrasting-cases table" in Mental model [V]. The evidence supports asking the learner to do the comparison, then stating the principle. Strength: meta-analysis.

### 6.5 Transfer to reading and debugging real PyTorch

- Transfer between situations that differ on the surface is unreliable unless the learner has abstracted the principle and is cued to the mapping (Barnett and Ceci 2002; Perkins and Salomon 1992) [U]. No study I found measures transfer from a toy framework to a production one; TinyTorch lists "debugging transfer" as future work [V].
- What the general evidence supports: (1) comparing the learner's implementation with the real one (section 6.4); (2) elaborative "why" questions about design choices, rated moderate utility by Dunlosky et al. [S]; (3) practice on the target task itself, which here means reading real `torch` behavior and source and predicting it.
- Common practice in MiniTorch and TinyTorch is to mirror PyTorch's names and API so the mapping is one to one [V for both sites stating a Torch-compatible API]. There is no evidence on whether this helps transfer; it is cheap and plausible.
- Strength: meta-analysis for comparison; opinion for the specific toy-to-real claim.

---

## 7. Motivation and the sense of accomplishment

### 7.1 Self-determination theory

- Howard, Bureau, Guay, Chong, Ryan (2021), Perspectives on Psychological Science 16, 1300-1323: 344 samples, 223,209 students; more autonomous motivation goes with better performance, persistence, and well-being (correlational) [S]. Bureau, Howard, Chong, Guay (2022), Review of Educational Research: 144 studies; satisfaction of the need for competence is the strongest predictor of self-determined motivation, then autonomy, then relatedness [S].
- For a solo adult: competence comes from visible, real progress; autonomy from choice (order where dependencies allow, when to open hints, optional extensions); relatedness is mostly absent, and the nearest substitute is connection to the practice ("this is what `torch.Tensor.view` does"). Strength: meta-analyses of correlational data.

### 7.2 Self-efficacy and mastery experiences

- Bandura's four sources: mastery experience, vicarious experience, persuasion, physiological state. Byars-Winston, Diestelmann, Savoy, Hoyt (2017), Journal of Counseling Psychology: 61 studies, N = 8,965; performance accomplishments have by far the strongest unique association with self-efficacy, and the other sources add little once it is controlled [S]. Usher and Pajares (2008), Review of Educational Research 78, 751-796: mastery experience correlated with self-efficacy in every study reviewed, median r = .58 [S].
- The attribution matters: a success the learner credits to the hints or the skeleton is a weaker mastery experience than one credited to their own work (Bandura 1997) [U]. This is the theoretical argument against over-scaffolding the milestone lessons. Strength: meta-analysis, correlational.

### 7.3 Effort, ownership, and the IKEA effect

- Norton, Mochon, Ariely (2012), Journal of Consumer Psychology 22, 453-460: people value things they built more than identical pre-built ones, but only when they finish; the effect disappeared when participants failed to complete the build or built and then took it apart [S]. Sarstedt, Neubert, Barth (2017), Journal of Marketing Behavior, replicate and tie it to psychological ownership [S].
- Caveat: these are valuation studies of consumer objects, not learning studies. They support two narrow points: completion is required for the ownership payoff, and the learner's library should stay recognizably theirs (their own code accumulates and is not replaced by reference code without their choice). Strength: replicated experiments in a different domain.

### 7.4 Progress and goal gradients

- Amabile and Kramer (2011), The Progress Principle: in about 12,000 diary entries from 238 knowledge workers, the best predictor of a good work day was progress on meaningful work, usually a small step; setbacks had a larger negative effect than progress had a positive one [S]. Observational.
- Goal gradient (Kivetz, Urminsky, Zheng 2006, Journal of Marketing Research 43, 39-58): effort increases as a goal gets closer [U]. Consumer reward-program research.
- Implication: show progress toward the next working capability, and space milestones so one is always near. Strength: single large observational study and consumer research.

### 7.5 Difficulty calibration

- Flow. Fong, Zaleski, Leach (2015), Journal of Positive Psychology 10, 425-446: meta-analysis of 28 studies; the relation between challenge-skill balance and flow is moderate, and clear goals and a sense of control matter about as much [S].
- The 85% rule. Wilson, Shenhav, Straccia, Cohen (2019), Nature Communications 10:4646, DOI 10.1038/s41467-019-12552-4: for gradient-descent learners on binary classification with Gaussian noise, the training error rate that maximizes learning speed is about 15.87% [S]. It is a mathematical result about a model class, checked on simple perceptual tasks. It says nothing about first-submission pass rates on programming problems. Do not use it to set difficulty targets. Strength as applied to this course: none.
- No evidence gives an optimal failure rate for complex problem solving.

### 7.6 Stuck alone

- Beck and Gong (2013), "Wheel-Spinning: Students Who Fail to Master a Skill", AIED 2013, LNCS 7926, 431-440: a sizable minority of tutor users keep practicing without reaching mastery; more attempts do not fix it [S].
- Self-paced online courses lose most learners. One programming MOOC had 45% retention on a fixed schedule and 13% self-paced (Noponen et al. 2020, IEEE FIE; confounded by who enrolls) [S]. Reich and Ruipérez-Valiente (2019, Science 363, 130-131) report low and unimproved completion across edX courses [S].
- TinyTorch's own advice: "Students experiencing unproductive frustration should seek help rather than persisting solo" [V]. A solo learner has only the app. The graded hints, the editorial on request, and a way to move on with a working library are the only help available. Productive failure requires that the struggle ends in consolidation; struggle that ends in quitting is the unproductive kind.
- Strength: single studies and observational data; the direction is consistent.

### 7.7 Milestones

- TinyTorch defines milestones as runs that import only the learner's package and reproduce a known result (perceptron, XOR, an MLP on digits, a CNN, a small transformer), with the rule "Correctness matters more than speed" [V]. No outcome data.
- nand2tetris opens by showing games running on the finished computer and tracing them down to the gates [V] (syllabus week 1), which sets a concrete, visible end goal.
- Supported by the evidence above: milestones as mastery experiences (7.2), completion required (7.3), progress visible (7.4). Good candidates: "my tensor passes the same view and broadcasting cases as NumPy"; "my gradient checker catches every planted bug"; "my RNN overfits the tiny task and every hand-derived gradient matches finite differences"; "my autodiff gradients match my hand-derived RNN gradients"; "my gradients match PyTorch's" (where a framework is available). The fourth one ties the three parts together and makes Part 2 the oracle for Part 3.
- Strength: experience reports plus general motivation evidence.

---

## 8. Mathematics inside programming

- I found no education research on teaching backpropagation or matrix calculus to engineers, and none comparing derive-then-code with code-then-derive. The search returned course notes and tutorials only. The evidence is too weak to decide the order.
- What transfers from adjacent evidence:
  - Worked derivations with fading (section 2.1): a fully worked derivation for one operation, then derivations with the last step left out, then the first step, with a prompt to name the rule used. Replicated with novices in probability; a reasonable extrapolation.
  - Concreteness fading (section 4.5): scalar case with numbers, then a small vector case with indices, then the tensor form.
  - Numeric checking as feedback: a finite-difference check gives immediate, specific, self-generated feedback on a derivation. It is corrective feedback, not explanatory: it says which gradient is wrong, not why (section 5.1).
  - Prediction (section 4.2): predict the shape and the sign of a gradient before deriving it.
- Dimension analysis ("the gradient has the shape of the thing it is taken with respect to; find the product of the available factors that has that shape") is a common practitioner device, taught for example in University of Michigan EECS course notes [S] (https://web.eecs.umich.edu/~justincj/teaching/eecs442/notes/linear-backprop). No study of its effect. It has a known failure: when dimensions coincide (square matrices, equal batch and hidden sizes), a wrong expression has the right shape. Test cases should use distinct sizes on every axis so a shape error cannot hide. This last point is my reasoning, not a finding.
- A weak argument for code-then-derive at the first encounter: a numeric gradient (finite differences) can be coded before any derivation and gives the learner a concrete target to explain, in the spirit of problem-first designs (section 2.3). A weak argument for derive-then-code: backward functions are high element-interactivity content where explicit instruction first is safer (section 2.2). A sequence that satisfies both: build the numeric checker first, see a worked derivation for one operation, then derive and code the others with fading, checking each numerically.
- Strength: opinion and extrapolation throughout.

---

## 9. What existing from-scratch courses report

Headline: none of these has a published controlled evaluation of learning. What exists is stated design rationale and experience reports.

### TinyTorch (MLSysBook), Reddi 2026, arXiv:2601.19107 [V]

- 20 modules building a PyTorch-compatible framework in pure Python; assumes NumPy proficiency and basic neural network familiarity.
- Stated principles: "progressive disclosure" (the Tensor has no gradient features until Module 06, when autograd is added to the existing class by monkey-patching, justified by cognitive load theory); "systems-first" (memory profiling from Module 01; convolution as seven explicit loops so the cost is countable); a Build, Use, Reflect cycle; unit tests plus integration tests; six historical milestones using only the learner's code.
- The paper cites constructionism, cognitive apprenticeship, productive failure, threshold concepts, cognitive load theory, and transfer as rationale. These are citations, not tests.
- Evaluation: none. "Empirical validation of learning outcomes remains future work." Planned: pilots measuring cognitive load, comparisons with application-first teaching, longitudinal tracking.
- Admitted trade-offs: monkey-patching is global state; pure Python is slow; "Students cannot skip tiers".
- The paper gives an example of a failure unit tests miss: a Linear layer that passes its unit tests but breaks gradient flow because it used NumPy directly. That is an argument for integration tests at each milestone.
- The paper is internally inconsistent in places (whether gradient attributes exist from Module 01; Adam's memory multiple), so treat details with care.

### MiniTorch (Rush, Cornell Tech) [V for the site, https://minitorch.github.io/]

- "A diy teaching library for machine learning engineers who wish to learn about the internal concepts underlying deep learning systems"; "a pure Python re-implementation of the Torch API designed to be simple, easy-to-read, tested, and incremental". Learners fill in TODOs and pass a supplied unit test suite; there are visualization tools.
- Order: fundamentals (including property testing), autodiff on scalars, then tensors, then efficiency, then networks. Scalar autodiff comes before tensors, the opposite of the plan for this course (tensors first, then tensor autodiff).
- I found no paper or evaluation.

### CMU 10-414/714 Deep Learning Systems (Kolter, Chen) [S]

- Students build "needle": autodiff, modules and optimizers, an NDArray backend for CPU and GPU, then convolutional and sequence models, then a final project. Course site: https://dlsyscourse.org/. I found no experience report or evaluation.

### Karpathy, Neural Networks: Zero to Hero [S]

- Starts with micrograd (scalar autograd, about 150 lines) built live, and later has a lecture on deriving a network's backward pass by hand without `loss.backward()`. His 2016 essay "Yes you should understand backprop" argues that backpropagation is a "leaky abstraction" and gives failure cases a user cannot diagnose without knowing the internals (https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b; the page refused access, so the content is from secondary summaries). Opinion; no evaluation.

### nand2tetris (Nisan and Schocken)

- Each module comes with "a design document, an API, an executable solution, a test script (illustrating what the module is supposed to do), and a detailed implementation plan (proposing how to build it)". The first session demonstrates games running on the finished machine and traces them down to the Nand level. Only prerequisite: programming experience [V] (CS101 syllabus hosted on nand2tetris.org).
- Twelve projects in two parts, hardware then software [V] (https://www.nand2tetris.org/course).
- The supplied simulator substitutes a built-in version of any chip the learner has not built, so an unfinished project does not block later ones [S] (project pages via search).
- Papers: Schocken, Nisan, Armoni (2009), "A synthesis course in hardware architecture, compilers, and software engineering", SIGCSE '09 [S]; Schocken (2024), "Nand to Tetris: Building a Modern Computer System from First Principles", Communications of the ACM 67(5), 76-85, DOI 10.1145/3626513 [S] (403 on fetch). Each project "presents and motivates" an abstraction, then gives guidelines for implementing it on top of modules from earlier projects.
- I found no learning-outcome data or controlled study. It is the most widely used course of this kind, not a well-evaluated one. Its claim to "best-studied" rests on descriptive papers.

### Crafting Interpreters (Nystrom) [V] (https://craftinginterpreters.com/introduction.html)

- "Every single line of code needed is included." No parser generators, to "ensure there are no dark corners where magic and confusion can hide". Chapters end with challenges that go beyond the text, to be done in a copy because later chapters assume the unmodified code. Two implementations: the first for concepts and correctness, the second for how a real one works. Design notes are separate short essays.
- It is a guided walkthrough, not a problem set: the reader types supplied code. A reviewer calls the full code listing both the strength and the weakness [S]. No evaluation.

### Build Your Own X style courses

- I did not find any published evaluation or pedagogy paper. My searches on this item were not exhaustive.

### Patterns shared across these courses (description, not evidence of effect)

1. Fixed interfaces and supplied tests for every stage.
2. Show the finished artifact first.
3. Each stage builds on the previous one, with some protection against one failure blocking the rest (nand2tetris: built-in chips; TinyTorch: none, and it says tiers cannot be skipped).
4. Leave out production concerns (speed, error handling) to keep the core visible.
5. Mirror the real system's names.
6. Milestones are real results obtained with only the learner's code.
7. No "magic" dependencies.

---

## Design rules for this course

Each rule is one sentence, followed by what it rests on and how strong that is. "Extrapolated" means the evidence comes from novices or another setting.

1. **Scaffold the domain, not the programming.** Give explicit explanation and a worked example for each new tensor or autodiff mechanism, and leave code structure, naming, and decomposition to the learner. Rests on worked examples (meta-analysis, g = 0.48, novices) and expertise reversal (meta-analysis, 60 studies; under-supporting novices costs more than over-supporting experts). Strong for the principle; extrapolated to "expert programmer, domain novice".

2. **State the notional machine once and keep one picture for it.** The primer of each part defines the machine (flat buffer plus offset, shape, strides; graph plus backward functions plus reverse topological walk), and every statement, figure, hint, and editorial uses the same picture and vocabulary. Rests on notional machine research (reviews, novices) and multiple-representation work showing that learners must be helped to link representations. Moderate; extrapolated.

3. **Open each new idea with a prediction that targets the likely bug.** Put one predict-then-reveal check in Mental model before the specification is used, aimed at the specific misconception (for example what `strides` is after `permute`, or the shape of the gradient reaching a broadcast operand). Rests on the prequestion meta-analysis (g = 0.54, but only for the questioned content) and problem-solving-first (g = 0.36 for conceptual knowledge). Moderate; the benefit is narrow, so one targeted check beats several generic ones.

4. **Use attempt-first only for concepts, and always follow it with the canonical answer.** Before explaining a design idea (free transpose, why a view needs an offset, why gradients accumulate), ask the learner to propose one in a sentence or a few lines, and make the reveal compare common proposals with the real design. Rests on Sinha and Kapur 2021 and Loibl et al. 2017: the benefit depends on consolidation and does not show for procedural skill; scaffolded problem solving does equally well. Moderate; no studies with solo adults.

5. **Fade worked examples within a group of lessons, not across the whole course.** The first lesson on a mechanism has a full worked example with domain subgoal labels; the next asks for the last steps; the last gives only the specification. Rests on Renkl and Atkinson (replicated experiments, novices) and subgoal labels (replicated, novices). Moderate; note this departs slightly from the house rule that higher tracks carry no subgoal comments, by putting the labels in the worked example and editorial, not in the starter.

6. **Fix interfaces in the starter and leave bodies empty.** Give exact signatures, the data layout the judge relies on, and the docstring; do not give partial bodies with blanks or line-ordering tasks. Rests on completion problems (single studies, novices only), expertise reversal, and the stated purpose of Parsons problems (blank-page load for novices). Weak for experts either way: there is no direct evidence that a skeleton helps or hurts them.

7. **Keep each lesson's change local.** A lesson adds or changes one method or one small group, and the statement says which existing parts it relies on so nothing else must be re-read. Rests on cognitive load theory and on TinyTorch's and nand2tetris's stated practice. Theory plus experience reports; no controlled evidence on growing codebases.

8. **Never let one unsolved lesson block the rest of the part.** After the editorial is opened, let the learner adopt the reference implementation of that piece so later lessons run on a working library, and mark it as adopted, not solved. Rests on nand2tetris's built-in chips (experience report), wheel-spinning (single studies), and self-paced dropout data (observational). Moderate in direction; the specific mechanism is unevaluated. It trades some ownership (rule 16) for continuity, so it should be the learner's choice.

9. **Make failure messages name the broken invariant.** Beyond "expected, got", public-case messages for this course should state the rule that the output violates and show the internal state involved (shape, strides, offset, or which node's gradient differs and by how much). Rests on Wisniewski et al. 2020 (meta-analysis: corrective d = 0.46, high-information d = 0.99). Strong for the principle.

10. **Do not fight trial and error with limits; make thinking cheaper than resubmitting.** Give the scratchpad a way to print internal state, and put the prediction before the first run. Rests on autograder studies (one quasi-experiment, one randomized comparison) showing students substitute the grader for thought; their remedy (penalties, caps) conflicts with the app's no-policing rule. Evidence that the non-punitive alternative works: none found. Weak.

11. **Have the learner build the oracle, and judge the oracle.** The gradient checker is its own early lesson, tested by whether it accepts a correct backward function and rejects each of several planted wrong ones; later lessons tell the learner to run it before submitting. Rests on Examplar (single study: examples checked against good and bad implementations, positive to neutral effects) and feedback research. Evidence that student-written tests in general improve learning is weak and mixed, so do not require test writing elsewhere.

12. **Use distinct sizes on every axis in public and hidden cases.** No square matrices and no equal batch and hidden sizes in gradient or broadcasting tests, so a shape-plausible wrong answer fails. Rests on reasoning about the failure mode of dimension analysis. Opinion; no study.

13. **Teach each derivation as a faded worked derivation checked numerically.** One operation is derived in full (scalar numbers, then indices, then tensor form), the next ones leave steps to the learner, and each is confirmed with finite differences before coding moves on. Rests on fading and concreteness fading (experiments, novices, other domains). Weak for this content. Whether to derive first or code first is undecided by evidence; the numeric checker can come first without settling it.

14. **Make interactive figures require an action.** Each use of a visualizer comes with a task (predict what it will show, or set its controls to produce a stated outcome), not only "explore". Rests on Hundhausen et al. 2002 and Naps et al. 2002 (meta-study and working group; engagement matters more than content) and Sorva et al. 2013 (which level of engagement is best is unsettled). Moderate.

15. **Make spaced reviews retrieve the mechanism, not the code.** Reviews ask the learner to predict strides or gradients for a new case, re-derive a backward function, or find the bug in a broken variant, and they mix easily confused operations. Rests on retrieval practice (meta-analyses, g about 0.5), spaced retrieval (g = 0.74), and interleaving for confusable categories (g = 0.42, strongly moderated). Strong for simple material, thinner for complex skills; the claim that API reuse is not retrieval is inference.

16. **End each group with a comparison against the real library, then state the principle.** The editorial's "In the wild" puts the learner's design beside NumPy's or PyTorch's on one specific point, asks what is the same and what differs, and then explains why the real library chose as it did. Rests on case comparison (meta-analysis, d about 0.5, larger when similarities are sought and the principle follows) and analogical encoding (replicated experiments). Moderate; transfer from a toy framework to a real one has not been measured by anyone.

17. **Place a milestone at the end of each group, defined as a real result from only the learner's code.** Examples: views and broadcasting agree with NumPy on a case table; the RNN overfits the tiny task with all gradients matching finite differences; the autodiff library reproduces the hand-derived RNN gradients; gradients match PyTorch's. Rests on mastery experience as the main source of self-efficacy (meta-analysis, correlational), the IKEA effect's completion condition (replicated, different domain), the progress principle (observational), and TinyTorch's and nand2tetris's practice (no outcome data). Moderate.

18. **Keep milestone lessons free of solution-bearing hints.** Hints on a milestone point back to earlier lessons and to the learner's own checker, so the success is attributable to the learner. Rests on self-efficacy theory (attribution) and tutoring research on bottom-out hints (correlational, contested). Weak; it is in tension with rule 8, which is why the editorial remains available on request.

19. **Show the whole build before the first lesson and the current position in every lesson.** Start each part with the finished artifact running (and what it will be able to do), and put the map figure with "this lesson" highlighted after the opening paragraph. Rests on advance organizers (old meta-analysis, small effect), goal-gradient and progress findings (consumer and workplace research), and nand2tetris's first session. Weak but cheap.

20. **Do not set difficulty by a target failure rate.** Calibrate by whether a learner who has done the previous lessons can finish with at most the first two hints, and treat repeated failed submissions with no change in approach as a signal to offer the next hint. Rests on the absence of evidence: the 85% rule is a result about gradient-descent classifiers, flow research shows only a moderate link to challenge-skill balance, and wheel-spinning studies show that more unaided attempts do not help. This rule is mostly a warning against a popular but unsupported practice.

### Where the evidence is too weak to decide

- Whether building from scratch produces better understanding or transfer than guided study of a reference implementation. No controlled study exists, including for TinyTorch, MiniTorch, 10-714, and nand2tetris.
- Derive-then-code vs code-then-derive.
- Scalar autodiff before tensors (MiniTorch, Karpathy) vs tensors before tensor autodiff (this course, TinyTorch). No comparison exists.
- Skeleton vs blank file for expert programmers.
- Whether mirroring PyTorch's API improves transfer to reading PyTorch.
- Whether self-explanation prompts add to worked examples (two meta-analyses point in different directions).
- Any numeric target for difficulty.

### Claims I could not verify in this session

- The exact text on Feynman's blackboard (photo exists in the Caltech Archives; wording from secondary sources only).
- Pooled effect sizes in Tetzlaff et al. 2025.
- Result details of Margulieux, Morrison, Decker 2020.
- The exact overall effect in Alfieri et al. 2013 (0.50 vs 0.60 in secondary sources).
- Full text of Kirschner et al. 2006, Sinha and Kapur 2021, Hundhausen et al. 2002, Rozenblit and Keil 2002, Wilson et al. 2019, Schocken's CACM 2024 article, and Karpathy's essay (publisher or host refused access; claims rest on abstracts and secondary descriptions).
- Everything marked [U]: Chen, Kalyuga, Sweller on generation with complex material; Ashman, Kalyuga, Sweller 2020; Catrambone 1998 details; Morrison et al. 2015; Lopez et al. 2008; PRIMM 2019 results; Fyfe et al. 2014; Chi 1989 and 1994; Kulik and Kulik 1988 and Shute 2008; Luiten et al. 1980; Kivetz et al. 2006; Barnett and Ceci 2002; the Naps engagement levels; project-based learning meta-analyses; Bjork's and Bandura's specific statements.
