# The Improvising Musician: Prior Art, Formalisation, Data and Evaluation for a Real-Time Jazz and Blues Ensemble Model

## Summary

This report surveys what is known about building a software musician that improvises with people. The system listens to an ensemble and plays one part in real time, for example the bass, the drums or the piano. It does not generate sound. It generates **MIDI**: a stream of note events (which pitch, when it starts, how loud, when it stops) that a synthesizer or sampler turns into sound. The input is other players' notes, either as MIDI from electronic instruments or produced from live audio by **audio-to-MIDI transcription** (software that turns a recording into notes). The model must **predict ahead**, choosing its next notes before they are due, so that they sound on the beat, or deliberately just off it, as human players do.

Three use cases are in scope:

- **Use case 1: an adaptive rehearsal band.** A practising musician plays, and the system supplies a rhythm section, such as drums and double bass, or drums and piano or guitar. Unlike a recorded backing track, it follows the player's tempo, style and choice of key, and can move from one tune to the next.
- **Use case 2: playing with an artist's style.** The system plays in the style of a specific musician (for example a trumpeter or drummer), learned with the artist's or estate's permission, and responds live to the human.
- **Use case 3: an ensemble of models.** Any member of the group can be an instance of the model, with humans and models playing together.

The work is organised around six capabilities that an improvising musician needs. They are this project's own working breakdown, and the report tests it against the research literature:

- **(a) What we are playing:** the chord progression, the song form (for example the 12-bar blues, or the 32-bar AABA form of many standards) and the melody.
- **(b) Listening to the others:** what the other players are actually playing.
- **(c) How we are playing:** the style and the mood.
- **(d) Rhythm and position:** timing, the beat, and where the music is in the form.
- **(e) Prediction:** forming a continuation of the music and of one's own part.
- **(f) Self-listening:** hearing how one's own playing fits the ensemble: its role, whether it dominates or sounds weak, whether it suits the structure and mood. This is a musical judgement, not automatic mixing or loudness balancing.

Main findings:

1. **The breakdown matches established theory, but the capabilities are not separate modules.** Listening, prediction and self-listening, (b), (e) and (f), are best understood as one prediction loop working at several time scales, from milliseconds up to the whole tune. Section 1 sets out the theory.
2. **No published system covers all six capabilities.** Different systems solve prediction, multi-agent listening, conditioning on other parts and clock-synchronised output. None tracks song form or does self-listening (Section 4).
3. **Data is the main constraint.** Only one dataset, JazzSAMBA (2026), has separately recorded instruments, MIDI, chords and form labels for a jazz ensemble, and it covers 76 tunes. Blues is even less well served (Sections 6, 8 and 9).
4. **Evaluation methods exist for harmonic fit, groove and timing.** There is no standard measure of interaction or of how well a part fits the ensemble (Section 7).
5. **Two first milestones are defined** (Section 10). Milestone 1 is a MIDI duet to a metronome in a known key. Milestone 2 adds known progressions such as the 12-bar blues.

A note on sources. **Research references** are papers and academic datasets, cited as such. **Projects and products** are software or commercial offerings, open source or not, and are listed separately in Section 4. Where something is described from background knowledge rather than a checked source, the text says so.

## Key terms

- **Symbolic music:** music as note events (MIDI, scores) rather than audio.
- **Comping:** chordal accompaniment by piano or guitar behind a soloist. **Walking bass:** a bass line moving mostly in steady quarter notes through the chords.
- **Head:** the tune's written melody, usually played at the start and end. **Chorus:** one pass through the form. **Trading fours:** players alternating four-bar solos.
- **Swing and shuffle:** rhythmic feels where off-beat notes are played late, close to a triplet. **Microtiming:** small deliberate deviations from the beat grid.
- **Real-time and latency:** a system is real-time if its output arrives when it is needed. Latency is the delay between an input and the system's response.
- **Causal model:** a model that uses only past and present input, which any live system must be.
- **Autoregressive transformer:** a neural network that generates a sequence one token at a time, each conditioned on what came before. A **token** is one unit of the encoded music, such as a note's pitch or a time step.
- **Fine-tuning and RL:** fine-tuning adapts a pretrained model to new data. Reinforcement learning (RL) trains a model to maximise a reward, here a score for musical fit.
- **Stem:** the separate audio of one instrument in a recording. **Source separation:** software that splits a mix into stems.

## 1. The capability breakdown, tested against theory

### What fits established theory

Pressing's 1988 model is the main cognitive reference. It combines ideas from cognitive psychology into an early general theory of improvisation [[1](http://dub.ucsd.edu/Mu206/improv-methods.pdf)]. In this model:

- A **knowledge base** (learned vocabulary) and a **referent** (the tune and its form) guide real-time decisions.
- Output comes from continuous feedback between perception, cognition and movement [[2](https://github.com/realitydeslab/Improvise-Open-Endedness/blob/main/literature/improvisation-theory.md)].

In terms of the breakdown above, capability (a) is the referent plus the knowledge base, and (b), (e) and (f) are all parts of the feedback loop.

**Predictive processing** is a theory from neuroscience that the brain is constantly predicting its input and learning from the difference between prediction and reality. It supplies the mechanism for the loop. Brains pass predictions down a hierarchy of processing levels, and the mismatch with what is actually heard (the prediction error) corrects them [[3](https://discovery.ucl.ac.uk/10067144/9/Friston_PC_music_FINAL.pdf)]. Listening to music works the same way: listeners keep predicting what comes next [[4](https://discovery.ucl.ac.uk/id/eprint/10148463/8/Friston_Vuust_et_al_NRN.pdf)]. Syncopation and groove can then be read as prediction error measured against the metre [[5](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2014.01111/full)].

**IDyOM** (Information Dynamics of Music), a statistical model of how listeners expect the next note, goes further. It treats expectation, memory, segmentation and metre as products of one process of probabilistic prediction [[6](https://www.marcus-pearce.com/assets/papers/Pearce2018.pdf)].

Timing has a specific model from the study of how ensemble players synchronise. **ADAM** (the ADaptation and Anticipation Model) combines reactive error correction (adaptation) with predictive extrapolation from internal models (anticipation) [[7](https://pmc.ncbi.nlm.nih.gov/articles/PMC3677131/)]. This supports the design principle that the model should predict ahead rather than react.

### Self-listening (f), framed correctly

Peter Keller, a researcher in music psychology, describes three processes behind ensemble cohesion. Together they amount to self-listening, capability (f):

- **Auditory imagery:** a player anticipating both their own sounds and the other players' [[8](http://pkpublications.weebly.com/uploads/1/1/8/3/11835433/keller_joint-action-in-music_2008.pdf)].
- **Prioritised integrative attention:** attending closely to one's own actions and less closely to others', while still monitoring the combined ensemble sound [[8](http://pkpublications.weebly.com/uploads/1/1/8/3/11835433/keller_joint-action-in-music_2008.pdf)].
- **A shared goal:** a common idea of the ideal sound [[8](http://pkpublications.weebly.com/uploads/1/1/8/3/11835433/keller_joint-action-in-music_2008.pdf)].

EEG studies of live orchestras find neural correlates of players integrating and distinguishing self and others at the same time [[9](https://pmc.ncbi.nlm.nih.gov/articles/PMC9751440/)].

So (f) is an *appraisal*. The agent uses a forward model of its own planned part and compares the **combined** texture it predicts with the shared target. Does my part take the role it should? Is it as prominent as it should be? Does it fit the structure and the mood? Loudness is only one input to that judgement.

### Where the breakdown blurs things

- **(b), (e) and (f) are one loop, not three modules.** Modelling them separately would repeat the mistake that Pressing's feedback model, Keller's integrated attention and ADAM's internal models all avoid.
- **(c) mixes two things.** *Style* is a prior that stays fixed within a performance: a learned vocabulary, or an artist's voice. *Mood and energy* is a state that changes from moment to moment. They need different machinery: conditioning for style, tracking for mood.
- **(d) mixes two time scales.** Millisecond synchronisation is ADAM's territory, with corrections to phase and tempo. Knowing where the music is in the form, such as bar 25 of chorus 3, is belief tracking over discrete states.

## 2. Capabilities missing from the breakdown

The following are absent, or only implied:

1. **Initiative and autonomy.** George Lewis designed Voyager as a non-hierarchical partner. It produces complex responses *and* independent behaviour of its own [[10](https://www.homeworkforyou.com/static_media/uploadedfiles/LEWIS%20GEORGE%20-%20COMPUTERS%20COMPOSITION%20IMPROVISATION.pdf)]. A model that only predicts what fits will only accompany. It will never lead.
2. **Memory and motif development.** Reusing and transforming material from earlier in the performance. IDyOM's split between a long-term model and a short-term model (of this piece) is one mechanism.
3. **Segmentation and transitions.** Deciding when to change ideas is treated as a core problem in the cognitive study of improvisation [[11](https://www.scribd.com/document/718819481/DEAN-Roger-T-BAILES-Freya-Cognitive-processes-in-musical-improvisation)].
4. **Call-and-response and musical conversation.** Responding to *meaning*, which requires modelling another player's intent, not just predicting their notes. Monson's ethnography frames jazz as conversation. This is background knowledge and was not verified in this research.
5. **Negotiating roles and leadership.** Synchronisation studies assign a leader or withhold one [[12](https://brill.com/downloadpdf/view/journals/time/14/2/article-p121_1.pdf)]. Leadership negotiated live, such as trading fours or a soloist taking over, was not found in the literature.
6. **Narrative arc and intention.** Planning tension and intensity across a solo or a whole tune.
7. **Risk, error and recovery.** Choosing how far to depart from what is expected, and turning mistakes into material. No formal model was found.
8. **Endings, cues and visual signals.** IDyOM shows that cadence endings are more predictable [[13](https://www.marcus-pearce.com/assets/papers/SearsEtAl2018.pdf)]. But nods, eye contact and gestures cannot be seen in a MIDI-only setup.
9. **Social conventions.** Laying out behind a soloist, honouring the head and the form, and familiarity with particular co-players, which Keller lists as a factor in ensemble playing [[14](https://pkpublications.weebly.com/uploads/1/1/8/3/11835433/keller_2013_performancescience-2013.pdf)].

## 3. A formalisation

The proposal below synthesises the sources above. It has not been published as a complete system.

**Belief state.** The hidden state at time *t* is

*s = (position in the form, harmony, tempo and beat phase, roles of each player, intentions of each player, mood and energy)*.

- **Observations:** the incoming MIDI events from every other player (from transcription or a shared stream), plus the model's own output.
- **Style:** a fixed prior, carried as a conditioning token or an artist-specific adapter.
- **Fitting the earlier sections in:** this frames (a), (b) and (d) together as belief tracking, a partially observable decision problem, with Pressing's referent acting as a strong prior over position in the form.

**A generative model with several time scales:**

| Level | Time scale | What it predicts | Mechanism in the literature |
|---|---|---|---|
| Note and microtiming | 10–100 ms | Onset offsets, velocities | ADAM adaptation and anticipation |
| Beat and bar | 0.5–2 s | Next events of every part, own part included | Anticipatory or online transformers (AMT, ReaLchords) |
| Phrase | 2–10 s | Motif continuation, call-and-response | Short-term memory (IDyOM), similarity-conditioned models |
| Chorus and form | 10–60 s | Section boundaries, solo hand-offs, endings | Form belief tracking; cadence predictability |
| Performance arc | minutes | Energy and tension curve, segues | Not found (open problem) |

**Action.** The model samples its own part from the generative model, conditioned on the belief state. It commits notes one to two beats ahead and plays them against the beat clock.

**Self-listening.** The forward model predicts the *combined* texture given the planned action. It is scored against the shared target texture, defined by role, prominence, density and register. The score feeds back as a correction during playing, and as an RL reward during training.

**Initiative.** An intrinsic term rewards controlled surprise relative to the ensemble's predictions: Voyager's independence combined with IDyOM-style expectation. Without it, the model only ever follows.

## 4. Prior work mapped to the capabilities

Prior work falls into two kinds, kept apart here: **research systems**, described in papers, and **projects and products**, which are software anyone can use, open source or commercial. Some research systems also release code; that is noted.

### Research systems (papers)

| System (year) | Domain | Real-time | Capabilities (a–f) | Released code or weights | Evaluation |
|---|---|---|---|---|---|
| ReaLchords / ReaLJam (Google, 2024–25) | MIDI; human melody, model chords | Yes, plans ahead | a (harmony), b, d, e | Community PyTorch reimplementation with checkpoints [[15](https://github.com/lukewys/realchords-pytorch)]; licence not found | User study with experienced musicians |
| Anticipatory Music Transformer (Stanford, 2023) | MIDI; fills in parts around given ones | No (offline) | a, b, e | Weights believed public; licence not found | Listening test |
| Real-Time LM Jamming (2026) | MIDI; client/server serving | Yes, synchronised to a clock | d, e | Not found | Not found |
| Aria-Duet (EleutherAI, 2025) | Piano MIDI; turn-taking | Yes, hand-over based | b, e | Aria model weights on Hugging Face | System paper and demo |
| LiveBand (2026) | Audio | Yes, strictly causal | b, c, d, e | Not found | Not found |
| Latent diffusion + MAX/MSP (2026) | Audio | Yes, with look-ahead | b, d, e | Not found | Coherence, beat alignment, audio quality |
| Streaming accompaniment, StreamGen (2025) | Audio | Yes | b, d, e | Not found | Not found |

- **ReaLJam** is built on *anticipation*: the agent keeps predicting how the performance will unfold and shows its plan to the user [[16](https://arxiv.org/abs/2502.21267)].
- **The Anticipatory Music Transformer** matches ordinary note-by-note generation and can also fill in missing parts, including accompaniment [[17](https://arxiv.org/html/2306.08620v2)].
- **Real-Time LM Jamming** argues that speed alone does not make a system real-time [[18](https://arxiv.org/abs/2606.11886)]. Its server's outputs are synchronised to an external clock [[19](https://arxiv.org/html/2606.11886v1)]. That is the mechanism needed for notes to arrive on the beat.
- **Streaming audio accompaniment** faces a basic trade-off between how far ahead the model can look and how long each generated chunk is [[20](https://huggingface.co/papers/2510.22105)].
- **Historical research systems**, described from background knowledge and not re-verified: George Lewis's *Voyager* (an autonomous improvising partner), *GenJam* (a genetic-algorithm soloist that trades fours), Pachet's *Continuator* (continues what the player just played), *BachDuet* (a real-time counterpoint duet, the template for Milestone 1), *SongDriver* (low-latency accompaniment) and Georgia Tech's *Shimon* (a marimba-playing robot that uses visual cues).

### Projects and products

| Project | Type | What it does | Capabilities | Licence |
|---|---|---|---|---|
| Somax2 / OMax / DYCI2 (IRCAM) | Research software, free | Multi-agent co-improvisation from a corpus of recorded material, in Max and Max for Live | a, b, c, e | Not verified |
| Magenta RealTime 2/3 (Google) | Open model | Real-time audio music generation, steered by text or audio | c | Apache-2.0 code, CC BY 4.0 weights |
| duetto (2026) | Open-source hobby project | Real-time jazz trio partner for a MIDI keyboard | a, b, e | Not verified |
| Impro-Visor | Open-source education software | Grammar-based jazz solos over lead sheets; not live | a, c | GPL (background) |
| Band-in-a-Box (PG Music) | Commercial | Backing tracks generated from chord charts; mostly not reactive | a, c | Commercial |
| Antescofo (IRCAM) | Research software | Follows a performer through a written score and keeps accompaniment in time | d | Not verified |
| MMA, Musical MIDI Accompaniment | Open source | Renders MIDI backing tracks from chord files (Section 9) | a | GPL |

- **Somax2** continuously listens and adapts to musicians or other agents [[21](https://reach.ircam.fr/index.php/2024/04/20/cocreative-interaction-somax2-and-the-reach-project-2/)]. It is the closest existing work to use case 3, though it recombines recorded material rather than learning a neural model.

**No system, research or product, covers form tracking or self-listening (f).** Those are the two areas where this project would be new.

## 5. Methods for the building blocks

### Backbone models

- **The Anticipatory Music Transformer** places the conditioning parts ahead of the events they control in the token sequence. That makes it the natural design for "generate my part given everyone else's".
- **Aria** is a 1B-parameter LLaMA-style model trained on about 60,000 hours of solo-piano transcriptions [[22](https://github.com/eleutherai/aria)]. It covers piano only.
- **Moonbeam** was pretrained on 81.6K hours and 18B tokens of MIDI across many instruments [[23](https://arxiv.org/pdf/2505.15559)].
- **Licences** for all three were not verified.

### Online generation and RL

ReaLchords pretrains an online model by maximum likelihood, then fine-tunes it with RL for live use [[24](https://arxiv.org/pdf/2506.14723v1.pdf)]. Its reward model scores both harmonic and timing coherence [[24](https://arxiv.org/pdf/2506.14723v1.pdf)]. A follow-up adds a discriminator so the policy cannot "collapse to trivial outputs" [[25](https://arxiv.org/pdf/2511.17879v1)]. That risk matters directly for any reward for fit or self-listening.

### Timing representation

REMI encodes time as Bar and Position tokens, so it is relative to the beat [[26](https://miditok.readthedocs.io/en/stable/tokenizations.html)]. A recommended extension is a signed microtiming offset token added to each grid position, so that swing, laying back and rushing are modelled explicitly.

The literature still debates whether small timing deviations actually add to the swing feel [[27](https://arxiv.org/html/1904.03442v1)]. That argues for learning the offsets from data rather than hard-coding a swing ratio.

### Beat tracking

- **BeatNet+** tracks beats and downbeats in real time with competitive latency [[28](https://transactions.ismir.net/articles/10.5334/tismir.198)].
- **Beat This!** is more accurate but works offline [[29](https://github.com/CPJKU/beat_this)]. Use it to annotate the training corpus.
- **Score followers** that track tempo and position together are the template for following the form [[30](https://wp.nyu.edu/ismir2016/wp-content/uploads/sites/2294/2016/08/maezawa-automatic.pdf)]. One example uses a particle filter for predictive tracking [[31](http://winnie.kuis.kyoto-u.ac.jp/members/okuno/Public/RSJ2010-Otsuka.pdf)].

### Gaps in the methods literature

No sources were found for:

- fine-tuning symbolic music models on one artist's style, with LoRA or style tokens
- modelling dynamics relative to the rest of the ensemble
- conditioning on mood or energy
- recognising chords and form in real time from live MIDI

## 6. Training data

| Dataset | Content | Size | Jazz ensemble alignment | Annotations | Licence |
|---|---|---|---|---|---|
| JazzSAMBA (2026) | Drums, bass, piano, trumpet, sax | 76 standards | Separate per-instrument audio and MIDI (true MIDI for drums and piano; MuScriptor transcriptions for the rest) | Bars, chords from lead sheets, sections, soloists | Not found |
| FiloSax + FiloBass | Sax; bass over commercial backing tracks | ~24 h sax; 48 bass tracks | Partial: sax and bass share the same backing tracks | Bass MIDI and MusicXML checked by hand | Not verified |
| Jazz Trio Database | Piano trio solos | 44.5 h | Separated stems | Automatic onsets and beats per player; piano MIDI | Not found |
| Weimar Jazz Database | Horn and other solos | 456 solos | Solo only | Melody, chords, form (hand-transcribed) | Not verified |
| PiJAMA | Solo jazz piano | >200 h | Solo | Automatic MIDI | CC BY-NC 4.0 |
| Aria-MIDI | Solo piano (filter by genre) | ~100,629 h | Solo | Automatic MIDI, metadata tags | Not verified |
| Groove MIDI / E-GMD | Drums | 13.6 h / 444 h | Drums only | Tempo-aligned; velocity | Not verified |
| iRealPro corpus / Jazz Harmony Treebank | Lead sheets | 1,186 charts | N/A | Chords, form, harmonic structure | Not verified |
| Slakh2100 | Rendered multitrack | 2,100 songs | Yes, but little jazz | Aligned MIDI | CC BY 4.0 |

Notes on the table:

- **JazzSAMBA** covers 76 standards played by eight musicians on drums, bass, piano, trumpet and saxophone, with audio for each instrument, mixes and MIDI [[32](https://arxiv.org/html/2609.34931)]. Its chord labels come from lead sheets, not from audio estimates [[32](https://arxiv.org/html/2609.34931)]. Its MIDI is ground truth only for drums and piano [[32](https://arxiv.org/html/2609.34931)]. It is the obvious benchmark for use cases 1 and 3, and it has 26 synchronous (live-band) takes that capture real interaction.
- **FiloBass** describes itself as a step toward a fully annotated jazz quartet dataset [[33](https://zenodo.org/records/10265335/files/000059.pdf)].
- **JTD** has 44.5 hours of piano solos accompanied by bass and drums [[34](https://transactions.ismir.net/articles/10.5334/tismir.186)]. It is the best source of real trio timing interaction, but bass and drums have timing only, with no pitch MIDI.
- **PiJAMA's** MIDI is non-commercial and transcribed from third-party recordings [[35](https://huggingface.co/cms-cambridge/music-transformer-mixed-symbolic-v1)].
- **Aria-MIDI** has about 1.19M files, roughly 100K hours [[36](https://huggingface.co/datasets/loubb/aria-midi)]. It is the scale option for pretraining on piano.

**Recommended data strategy:**

1. Pretrain on large solo and general collections: Aria-MIDI and PiJAMA for piano, GMD and E-GMD for drums, WJD for horn solos.
2. Fine-tune for ensemble behaviour on JazzSAMBA, FiloSax/FiloBass and JTD.
3. Grow the corpus with a custom pipeline: separate stems, transcribe each stem, track beats (as JTD does), then align to iRealPro charts for chords and form.

**For use case 2,** artist data almost always means commercial recordings. It needs permission from the artist or estate, the label (for the master recording) and the publisher (for the composition), and transcription errors should be expected in drums and horns. No large, commercially licensed jazz multitrack MIDI corpus was found. A commercial product would probably have to commission recordings, following the JazzSAMBA and FiloSax model.

## 7. Evaluation

### Offline metrics

- **Distribution metrics.**
  - **MGEval** compares feature distributions between generated and reference music, such as pitch-class histograms [[37](https://github.com/RichardYang40148/mgeval)].
  - **MusDr** was built to diagnose jazz output from the Jazz Transformer. It includes Pitch-Class Histogram Entropy and Grooving Pattern Similarity [[38](https://github.com/slSeanWU/MusDr)].
  - **Fréchet Music Distance** compares the distributions of learned embeddings [[39](https://arxiv.org/pdf/2412.07948.pdf)]. Compared against a reference set for one artist, it gives a measure of how close the style is.
  - **Check these metrics against human ratings.** Recent work tests how well such metrics agree with listening studies [[40](https://arxiv.org/html/2511.07268)].
- **Accompaniment fit.** Use ReaLchords-style harmonic and timing agreement between the live part and the generated part. **COCOLA** scores coherence between separate instrument tracks once the output is rendered to audio [[41](https://arxiv.org/abs/2404.16969v4)].
- **Timing.** Measure onset asynchrony against a reference, as in human-robot ensemble work [[42](http://winnie.kuis.kyoto-u.ac.jp/members/okuno/Public/IROS-WSRME-2010-Mizumoto.pdf)]. Add tempo and position tracking error, and beat F-measure for the tracker.

### Interaction tests (proposed, mostly not yet standard)

- **Perturbation tests.** ReaLchords evaluates adaptation to unfamiliar input [[24](https://arxiv.org/pdf/2506.14723v1.pdf)]. Extend this with scripted perturbations: a tempo change, a reharmonisation, a jump to a new section, a dynamic swell. Measure how long the model takes to re-lock, and how it responds.
- **Call-and-response.** Measure motif reuse and transformation after a stimulus phrase. No published metric was found.
- **Reciprocity.** Recent work on human-AI vocal ensembles models coordination as many-to-many reciprocal adjustment [[43](https://arxiv.org/pdf/2608.07376)]. That framing fits use case 3.

### Human evaluation

- **Turing tests** come in two forms: a single excerpt ("human or computer?") and a paired forced choice [[44](https://boblsturm.github.io/aimusic2020/papers/CSMC__MuMe_2020_paper_17.pdf)].
- **Critics** point out that Turing's original test was about the *quality of interaction* [[45](https://www.researchgate.net/publication/270056245_A_Turing_Test_for_Musical_Intelligence)]. For a playing partner, interactive studies with musicians are the stronger protocol. ReaLJam's study of experienced musicians jamming live is one example. Another is MMM-C's usability study, where users reported novelty, but also limits on control and predictability [[46](https://arxiv.org/pdf/2504.14071v1)].

## 8. Extending to blues: data and prior art

Blues is a natural first target: a fixed 12-bar form, a small set of chord changes and strong call-and-response conventions. But the search turned up even less blues data than jazz data. A follow-up search ran only two queries, so treat this section as a first pass.

### Data

| Dataset | Blues content | Size | Instruments | Annotations | Licence |
|---|---|---|---|---|---|
| Gangqinpu (2026) | Blues is one of its genres; blues share not found | 18,786 score–performance pairs, ~1,007 h audio | Piano | Note alignment, beats and downbeats | Not found |
| ComMU (NeurIPS 2022) | Has a genre field; blues share not found | 11,144 short MIDI samples (4–16 bars) | Several, with track-role metadata | Chords, BPM, key, genre | Not found |
| E-GMD / Groove MIDI | Shuffle and blues grooves likely, but count not found | See table above | Drums | Tempo, velocity | Not verified |

- **Gangqinpu** spans genres including jazz, rock and blues, with automatic note-level alignment and beat annotations [[47](https://arxiv.org/html/2610.34694v1)].
- **ComMU** has professionally composed MIDI samples with metadata [[48](https://github.com/POZAlabs/ComMU-code)]. The metadata includes track role and chord progression, which suits training a model to generate one part given the others [[49](https://github.com/Data-Science-Community-SRM/Rhythm-Generator/blob/main/README.MD)].
- **Ensemble blues data is scarce.** ImprovNet-2's catalogue of jazz trio references notes that its training pool had no exact-trio blues pieces at all [[50](https://github.com/keshavbhandari/improvnet_2)].
- **Not found or not verified:** blues subsets of Lakh, Slakh, Aria-MIDI and MetaMIDI (these could be filtered with genre tags), blues tabs in DadaGP, blues content in GuitarSet and GAPS, harmonica datasets, and any dedicated blues dataset from 2024–26. Note that many jazz corpora (WJD, iRealPro, JazzSAMBA) include 12-bar blues heads such as "Blue Monk" and "Billie's Bounce", so jazz-blues can be filtered out of the data already listed. That is an inference, not checked.

### Prior art

- **Eck & Schmidhuber (2002)** is the classic result: an LSTM that learned the 12-bar blues form and composed new melodies over it [[51](https://ieeexplore.ieee.org/document/1030094)]. It targeted a known limitation of earlier recurrent networks [[52](https://link.springer.com/chapter/10.1007/3-540-46084-5_47)]. It runs offline and was evaluated informally.
- **Grammar-based solos:** an implementation of Keller and Morrison's probabilistic grammar for improvisation, the same approach used in Impro-Visor [[53](https://github.com/pycsham/BluesSoloGenerator)].
- **Hobby generators:** a genetic algorithm for 12-bar blues solos [[54](https://github.com/superoven/MIDI-Generator)], and a multi-genre melody, harmony and bass generator that includes blues [[55](https://github.com/medyassinekhlif/musicGen/blob/main/README.md)].
- **Not found:** real-time blues accompaniment, call-and-response blues models, blues guitar or harmonica AI, and latency figures. None of the blues systems found listens to other players. Real-time interactive blues is an open gap.

### Blues-specific modelling issues (design notes, not sourced)

- **Shuffle feel.** Triplet-based shuffle differs from bebop swing. Model it with the same continuous microtiming offsets proposed for jazz, learned per style, rather than a fixed swing ratio. Iyer's work on expressive microtiming in African-American music is the relevant background [[56](https://docdrop.org/download_annotation_doc/Iyer---2002---Embodied-mind-situated-recognition-and-express-7d640.pdf)].
- **Blue notes and bends.** These are central to blues guitar, harmonica and vocals. They need pitch-bend or MPE tokens, but most corpora above are note-on/off only, so bends are lost. Guitar Pro tab collections such as DadaGP may keep bend markings; unverified. Transcription models would also need to output pitch bend.
- **12-bar form tracking.** Simpler than jazz form, but a live tracker still needs to handle quick-change, 8-bar, 16-bar and minor blues, and turnarounds.
- **Call-and-response.** More explicit in blues than in bebop, which makes blues a good test bed for the missing call-and-response capability (Section 2). No dataset with labelled calls and responses was found.

## 9. Milestone 2 datasets, checked against primary sources

Milestone 2 (defined in Section 10) is play-along over simple known forms: the 12-bar blues, ii–V–I and circle-of-fifths progressions (chord sequences moving by fourths and fifths, the backbone of jazz harmony), modal vamps (long passages over one chord or scale) and, later, Indian raga. Each entry below was checked against the dataset's own page. "Not found" means the fetched page did not say.

| Dataset | Verified content | Licence | Access |
|---|---|---|---|
| FiloSax | 48 pieces of ~6 min; 7 stems each (bass+drums, piano+drums, 5 saxophonists); bar beats, chords, section labels, note annotations, MIDI | Not found | Project site |
| FiloBass | 48 hand-checked bass transcriptions over FiloSax tracks; aligned MIDI, MusicXML | Not found | Hugging Face, Zenodo |
| JazzSAMBA | 76 standards; shared bar grid; ground-truth MIDI for piano (and drums on async takes) | Not found | Zenodo (public) |
| Weimar Jazz Database | Solo transcriptions, release r2.2/v2.3; blues-form count not found | Not found | Public |
| iRealPro corpus / JHT | 1,186 lead sheets; JHT adds tree analyses with chords, beats, key | Not found | Zenodo / GitHub |
| Groove MIDI | 13.6 h, 1,150 files, 10 drummers; genres include blues, jazz, New Orleans | CC BY 4.0 | Open |
| E-GMD | 444 h, 43 kits | CC BY 4.0 | Open |
| Jazz Trio Database | ~45 h trio, automatic annotations | MIT (annotations only) | Annotations via mirdata; audio gated, research only |
| MMA | Chord file → MIDI accompaniment generator | GPL | Open; iReal import not confirmed |
| Saraga | Carnatic 249 recordings (52.7 h, 168 multitrack); Hindustani 108 (43.6 h) | "Creative Commons", variant not named | API or dump |

Notes:

- **FiloSax** is the closest public analogue to an Aebersold set: 48 multitrack recordings with 7 audio files each [[57](https://dave-foster.github.io/filosax/)], with bar-level beat and chord annotations [[57](https://dave-foster.github.io/filosax/)]. Its repertoire includes several blues heads (C Jam Blues, Now's The Time, Sonnymoon For Two).
- **JazzSAMBA** has a shared bar grid and public stems on Zenodo [[58](https://pnlong.github.io/jazzsamba-demo/)], with ground-truth MIDI limited to piano and some drums [[58](https://pnlong.github.io/jazzsamba-demo/)].
- **Groove MIDI** is the one clearly commercial-friendly source [[59](https://magenta.tensorflow.org/datasets/groove)], and so is E-GMD [[60](https://magenta.tensorflow.org/datasets/e-gmd)]. Shuffle and swing counts must be computed from its info.csv.
- **Jazz Trio Database** annotations are MIT, but the audio is not covered [[61](https://github.com/HuwCheston/Jazz-Trio-Database)].
- **MMA** can render synthetic backing tracks from charts [[62](https://www.mellowood.ca/mma/)]. GPL covers the tool; MIDI generated with it generally belongs to the user.
- **Saraga** is the starting point for raga: 168 Carnatic recordings with separate stems [[63](https://mtg.github.io/saraga/)], shared under unspecified Creative Commons licences [[64](https://repositori.upf.edu/server/api/core/bitstreams/57c9672f-95f5-438f-8d6b-a193155a325a/content)]. Hindustani has no multitrack. Tabla stroke data was not found.
- **Jamey Aebersold play-alongs** are a long-running commercial series of practice recordings: a rhythm section (piano, bass, drums) plays a tune's form with no soloist, with the chord charts in an accompanying book. They match this project's task closely. Volumes 5, 60, 88, 101 and 106 state that the left channel is bass and drums and the right is piano and drums [[65](https://www.jazzbooks.com/mm5/samples/V05ES.pdf)]. Bass and piano can therefore be separated from each other, but drums are on both sides. Vol. 88 is mostly blues. The recordings are all rights reserved [[65](https://www.jazzbooks.com/mm5/samples/V05ES.pdf)], so training beyond private research needs a licence.

### Counts computed directly from the data

The following were computed by downloading the datasets and querying them, not taken from papers.

- **Weimar Jazz Database** (release 2.1, [[66](https://jazzomat.hfm-weimar.de/download/downloads/wjazzd.db)]): 456 solos, about 200,800 notes, all monophonic, each with chord changes, beats and sections. Its licence, stored in the database itself, is the Open Database License (ODbL) with the Database Contents License: open data, commercial use allowed with attribution, and shared derived databases must keep the same licence. The underlying recordings and compositions keep their own copyrights.
  - **97 solos are on the 12-bar blues template**, about 21% of the database: 39,352 notes, 65 different tunes, 49 performers (most often Miles Davis, John Coltrane, Sonny Rollins, Eric Dolphy and Charlie Parker).
  - Of the 119 blues-related solos, the instruments are mostly horns (tenor sax 48, trumpet 27, alto sax 21, trombone 11); 104 are tagged swing feel; tempos run from slow (12) to up-tempo (38).
  - **20 solos** are on "I Got Rhythm" changes (rhythm changes, a standard 32-bar progression) and **25** are tagged modal.
- **Jazz Harmony Treebank** ([[67](https://github.com/DCMLab/JazzHarmonyTreebank)]): 1,170 lead-sheet chord progressions from the iRealPro corpus. 575 are 32 bars long, 62 are 16 bars and **45 are 12 bars**, nearly all blues (for example C Jam Blues, Straight No Chaser, Tenor Madness, Bags' Groove, Mr. P.C.). A rough pattern match finds about 12,700 minor-seventh-to-dominant moves (the "ii–V") among about 58,000 chord changes. 1,089 charts are in 4/4 and 78 in 3/4.
- **Groove MIDI Dataset** ([[59](https://magenta.tensorflow.org/datasets/groove)]): of 1,150 drum performances, only **4 files (about 5 minutes) are labelled blues shuffle** and 11 jazz swing; counting Purdie shuffle, rock shuffle and other shuffle labels gives about 49 shuffle or swing files. That is enough to fine-tune a shuffle feel, not to learn it from scratch. E-GMD re-renders the same performances on 43 drum kits, so it adds sound variety, not new grooves.

**Combined blues recipe.** The Weimar blues solos supply the soloist's side. Backing tracks for them can be rendered with MMA from the same chord changes, which the database stores at bar and beat level. Transposed into all 12 keys, that gives about 1,160 aligned soloist-and-band pairs: synthetic on the band side, suitable for pretraining. Fine-tuning then uses the real pairs in FiloSax and FiloBass.

## 10. First milestones

The research above points to a staged path. The first two milestones remove the hardest problems (live audio, tempo following, form tracking) so the core loop can be built and measured: listen to the other part, predict, commit notes ahead of time, play them on the beat.

### Milestone 1 (M1): a MIDI duet to a metronome

**What it is.** A performer plays a MIDI instrument (keyboard, or a MIDI-equipped wind controller or guitar) to a click at a fixed tempo, in a key chosen before starting. The system plays one other voice in real time through a synthesizer. Input and output are MIDI only, with no audio. It is functionally close to BachDuet, an earlier research system where a human and a model play two-voice counterpoint to a metronome (Section 4). There is no chord chart: only the key is known, so the model infers harmony from what the performer plays.

**What it removes.** No transcription delay or errors, no beat tracking (the metronome is the clock), no key detection, no form tracking, and quantised timing: notes sit on a grid, and swing is applied at playback as a fixed delay on off-beats.

**How it works.**
- Time is a grid of ticks, for example sixteenth notes or eighth-note triplets.
- Each tick, each voice gets one token: *hold*, *rest* or *new note* (pitch and velocity). Bar and beat position are tokens too.
- A small causal model (a transformer or recurrent network) reads both voices up to the current tick and predicts its own voice for the next tick.
- A scheduler collects the performer's notes for each tick, runs the model and sends the output at the next tick boundary. At 120 beats per minute a sixteenth note lasts 125 ms, which is ample time for a small model.

**How a user approaches it.** Choose a key, a tempo, a feel (straight or swing) and the system's role (bass line, or a second melodic voice). Start the click, count in for one bar, and play. The system starts on the downbeat. A session is recorded as a two-track MIDI file for later listening and scoring.

**How it is tested.**
- *Unit and timing tests:* replay recorded or scripted performer MIDI through the system with a simulated clock. Check that every output note lands on its grid tick, that no tick is missed, and measure the slack between the model's decision and the tick's deadline.
- *Real-time tests:* run on target hardware for 10 minutes; record the timing of each output note against the click.
- *Behaviour tests (scripted performer inputs):* silence; one held note; a scale; an arpeggio; playing out of the key; a sudden change from sparse to dense playing.

**How it is evaluated.**
- *Offline, on held-out duets:* prediction accuracy of the model's part (negative log-likelihood); how often its notes belong to the key and to the harmony implied by the performer; pitch-class and rhythm statistics compared with the training data (Section 7).
- *Responsiveness:* after a scripted change in the performer's input, how many beats until the model's output changes.
- *With musicians:* short sessions rated for fit, responsiveness and whether they would practise with it, with the model compared against a simple rule-based accompanist as a baseline.

**Done when** (proposed targets):
- Output timing error against the grid is under 5 ms for at least 99% of notes on target hardware, with no missed ticks in a 10-minute run.
- On held-out data, the model's notes are in key at a rate close to the reference duets and its prediction accuracy beats the rule-based baseline.
- In a small study (for example five musicians), the model is rated higher than the baseline on fit.

**Data.** Duet pairs from FiloSax and FiloBass (saxophone melody against the bass line on the same backing track), the Weimar Jazz Database solos against bass lines rendered from their chords, and transposition into all keys. Section 9 lists sizes and licences.

### Milestone 2 (M2): known progressions

**What it is.** The same setting as M1, still MIDI only and to a metronome, but the system is told the progression. It plays over a chord chart and keeps track of its position in the form. The system can play one or more rhythm-section parts (bass, comping piano, drums) behind the performer.

Progressions, in this order:
1. The 12-bar blues, in major and minor, with common variants (quick change to the IV chord in bar 2; turnarounds).
2. ii–V–I progressions and circle-of-fifths cycles, through all keys.
3. Modal vamps (one chord or scale for many bars).
4. Common 32-bar forms, such as rhythm changes.
5. Indian raga, as a separate later stage (M2 raga). A raga has no chord progression: it has a drone, a scale with rules about how melodies move, and a rhythmic cycle (tala). It needs a different conditioning input and pitch bends for its slides and ornaments; the Saraga dataset is the starting point (Section 9).

**What changes from M1.** The model receives a chart token for each beat (the current chord, plus bar and chorus number) and must keep playing correctly through the whole form, for any number of choruses. Learned microtiming (swing and shuffle feel learned from data rather than fixed) is added here.

**How a user approaches it.** Pick a tune or progression, a key, tempo, feel and which parts the system plays (for example bass and drums). The system plays a count-in and the band starts on bar 1; the performer solos or plays the head. The chart, with the current bar highlighted, can be displayed. Sessions are recorded as multitrack MIDI with the chart attached.

**How it is tested.**
- *Form tests:* run the system with no performer, and with scripted performers, for many choruses. Check that it always knows the current bar, and that the chords it plays match the chart, including at the turnaround and when the chorus repeats.
- *Coverage tests:* every progression type in all 12 keys and across a range of tempos (for example 60 to 240 beats per minute).
- *Interaction tests:* scripted performer behaviour (a busy solo, laying out for a chorus, a phrase left open for a reply) to check that comping density and dynamics respond.
- The M1 timing tests stay in place as regression tests.

**How it is evaluated.**
- *Harmonic agreement:* the share of the model's notes that are chord tones or accepted tensions for the chart chord at that moment, compared with real rhythm sections in FiloSax, FiloBass and JazzSAMBA.
- *Form adherence:* the share of choruses with no bar-position or chord error.
- *Groove:* rhythm-pattern similarity and swing-ratio distribution compared with real drummers and bassists (Section 7); this is where learned microtiming is judged.
- *Interaction:* change in the model's density and dynamics after scripted changes in the performer's input.
- *With musicians:* practice sessions compared against a static backing track generated from the same chart (MMA, or a commercial tool such as Band-in-a-Box), rated for feel, fit and responsiveness.

**Done when** (proposed targets):
- No form or chord-position errors across 100 choruses of each progression type in all keys.
- Harmonic agreement and groove statistics fall within the range of the real rhythm-section recordings.
- In a musician study, the system is preferred to the static backing track for practice.

**Data.** Synthetic backing tracks rendered with MMA from the 45 twelve-bar charts and the ii–V-rich standards in the Jazz Harmony Treebank, in all keys and at many tempos; the 97 Weimar blues solos as the performer side; FiloSax, FiloBass and JazzSAMBA for real interaction; Groove MIDI for drum feel (thin for shuffle, Section 9). A private collection of Aebersold play-alongs can be used for experiments but not shared or used in a product without a licence.

## 11. Unsolved challenges and where the project can contribute

1. **A computable measure of ensemble fit and prominence for (f).** Keller describes the process, but no quantitative model of role, prominence or fit was found. A learned critic trained on real ensemble takes such as JazzSAMBA's synchronous recordings could provide one: score the real take as fitting, and versions with the target part swapped, shifted or exaggerated as not fitting. It could serve as both a metric and an RL reward. It needs the anti-collapse safeguards that GAPT uses.
2. **Leadership and roles negotiated live** among humans and model instances: not found in the literature. Use case 3 needs explicit leader and role tokens, plus learned hand-over cues.
3. **Long-horizon intention.** Systems plan beats and phrases, not arcs across choruses or segues between tunes. This has to be added for the rehearsal band's song-to-song transitions.
4. **Risk and recovery.** No formal model exists of how much to depart from expectation, or of how to turn a mistake into material.
5. **Initiative versus fit.** Training for fit alone produces a follower. A controlled-surprise objective (Voyager plus IDyOM) is untested.
6. **Robustness to transcription noise and delay.** Live input arrives late and contains errors. Training with simulated delay and errors is necessary. Timing must come from a shared clock with notes committed ahead, as in Real-Time LM Jamming. Inference speed alone will not deliver it.
7. **Data and rights.** Blues is even worse served than jazz: no ensemble-aligned blues MIDI was found, and bends and blue notes are missing from most corpora.
   **Jazz data:** A small amount of clean ensemble data plus non-commercial transcriptions caps quality and use. Artist play-along (use case 2) depends on permission, and evaluating artist likeness is not standardised.
8. **Evaluating "saying something".** No metric captures musical conversation. Interactive studies with musicians, scored on agreed criteria, remain the reference.

**Caveats.** Much of the evidence comes from search snippets rather than full papers. Several licences and latency figures are marked "not found". The older systems and the theories of Johnson-Laird, Berliner, Monson and Blackwell/Bown/Young are background knowledge that was not re-verified. Check them before relying on specifics.


## References

\[1\] [http://dub.ucsd.edu/Mu206/improv-methods.pdf](http://dub.ucsd.edu/Mu206/improv-methods.pdf)

\[2\] [https://github.com/realitydeslab/Improvise-Open-Endedness/blob/main/literature/improvisation-theory.md](https://github.com/realitydeslab/Improvise-Open-Endedness/blob/main/literature/improvisation-theory.md)

\[3\] [https://discovery.ucl.ac.uk/10067144/9/Friston\_PC\_music\_FINAL.pdf](https://discovery.ucl.ac.uk/10067144/9/Friston_PC_music_FINAL.pdf)

\[4\] [https://discovery.ucl.ac.uk/id/eprint/10148463/8/Friston\_Vuust\_et\_al\_NRN.pdf](https://discovery.ucl.ac.uk/id/eprint/10148463/8/Friston_Vuust_et_al_NRN.pdf)

\[5\] [https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2014.01111/full](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2014.01111/full)

\[6\] [https://www.marcus-pearce.com/assets/papers/Pearce2018.pdf](https://www.marcus-pearce.com/assets/papers/Pearce2018.pdf)

\[7\] [https://pmc.ncbi.nlm.nih.gov/articles/PMC3677131/](https://pmc.ncbi.nlm.nih.gov/articles/PMC3677131/)

\[8\] [http://pkpublications.weebly.com/uploads/1/1/8/3/11835433/keller\_joint-action-in-music\_2008.pdf](http://pkpublications.weebly.com/uploads/1/1/8/3/11835433/keller_joint-action-in-music_2008.pdf)

\[9\] [https://pmc.ncbi.nlm.nih.gov/articles/PMC9751440/](https://pmc.ncbi.nlm.nih.gov/articles/PMC9751440/)

\[10\] [https://www.homeworkforyou.com/static\_media/uploadedfiles/LEWIS%20GEORGE%20-%20COMPUTERS%20COMPOSITION%20IMPROVISATION.pdf](https://www.homeworkforyou.com/static_media/uploadedfiles/LEWIS%20GEORGE%20-%20COMPUTERS%20COMPOSITION%20IMPROVISATION.pdf)

\[11\] [https://www.scribd.com/document/718819481/DEAN-Roger-T-BAILES-Freya-Cognitive-processes-in-musical-improvisation](https://www.scribd.com/document/718819481/DEAN-Roger-T-BAILES-Freya-Cognitive-processes-in-musical-improvisation)

\[12\] [https://brill.com/downloadpdf/view/journals/time/14/2/article-p121\_1.pdf](https://brill.com/downloadpdf/view/journals/time/14/2/article-p121_1.pdf)

\[13\] [https://www.marcus-pearce.com/assets/papers/SearsEtAl2018.pdf](https://www.marcus-pearce.com/assets/papers/SearsEtAl2018.pdf)

\[14\] [https://pkpublications.weebly.com/uploads/1/1/8/3/11835433/keller\_2013\_performancescience-2013.pdf](https://pkpublications.weebly.com/uploads/1/1/8/3/11835433/keller_2013_performancescience-2013.pdf)

\[15\] [https://github.com/lukewys/realchords-pytorch](https://github.com/lukewys/realchords-pytorch)

\[16\] [https://arxiv.org/abs/2502.21267](https://arxiv.org/abs/2502.21267)

\[17\] [https://arxiv.org/html/2306.08620v2](https://arxiv.org/html/2306.08620v2)

\[18\] [https://arxiv.org/abs/2606.11886](https://arxiv.org/abs/2606.11886)

\[19\] [https://arxiv.org/html/2606.11886v1](https://arxiv.org/html/2606.11886v1)

\[20\] [https://huggingface.co/papers/2510.22105](https://huggingface.co/papers/2510.22105)

\[21\] [https://reach.ircam.fr/index.php/2024/04/20/cocreative-interaction-somax2-and-the-reach-project-2/](https://reach.ircam.fr/index.php/2024/04/20/cocreative-interaction-somax2-and-the-reach-project-2/)

\[22\] [https://github.com/eleutherai/aria](https://github.com/eleutherai/aria)

\[23\] [https://arxiv.org/pdf/2505.15559](https://arxiv.org/pdf/2505.15559)

\[24\] [https://arxiv.org/pdf/2506.14723v1.pdf](https://arxiv.org/pdf/2506.14723v1.pdf)

\[25\] [https://arxiv.org/pdf/2511.17879v1](https://arxiv.org/pdf/2511.17879v1)

\[26\] [https://miditok.readthedocs.io/en/stable/tokenizations.html](https://miditok.readthedocs.io/en/stable/tokenizations.html)

\[27\] [https://arxiv.org/html/1904.03442v1](https://arxiv.org/html/1904.03442v1)

\[28\] [https://transactions.ismir.net/articles/10.5334/tismir.198](https://transactions.ismir.net/articles/10.5334/tismir.198)

\[29\] [https://github.com/CPJKU/beat\_this](https://github.com/CPJKU/beat_this)

\[30\] [https://wp.nyu.edu/ismir2016/wp-content/uploads/sites/2294/2016/08/maezawa-automatic.pdf](https://wp.nyu.edu/ismir2016/wp-content/uploads/sites/2294/2016/08/maezawa-automatic.pdf)

\[31\] [http://winnie.kuis.kyoto-u.ac.jp/members/okuno/Public/RSJ2010-Otsuka.pdf](http://winnie.kuis.kyoto-u.ac.jp/members/okuno/Public/RSJ2010-Otsuka.pdf)

\[32\] [https://arxiv.org/html/2609.34931](https://arxiv.org/html/2609.34931)

\[33\] [https://zenodo.org/records/10265335/files/000059.pdf](https://zenodo.org/records/10265335/files/000059.pdf)

\[34\] [https://transactions.ismir.net/articles/10.5334/tismir.186](https://transactions.ismir.net/articles/10.5334/tismir.186)

\[35\] [https://huggingface.co/cms-cambridge/music-transformer-mixed-symbolic-v1](https://huggingface.co/cms-cambridge/music-transformer-mixed-symbolic-v1)

\[36\] [https://huggingface.co/datasets/loubb/aria-midi](https://huggingface.co/datasets/loubb/aria-midi)

\[37\] [https://github.com/RichardYang40148/mgeval](https://github.com/RichardYang40148/mgeval)

\[38\] [https://github.com/slSeanWU/MusDr](https://github.com/slSeanWU/MusDr)

\[39\] [https://arxiv.org/pdf/2412.07948.pdf](https://arxiv.org/pdf/2412.07948.pdf)

\[40\] [https://arxiv.org/html/2511.07268](https://arxiv.org/html/2511.07268)

\[41\] [https://arxiv.org/abs/2404.16969v4](https://arxiv.org/abs/2404.16969v4)

\[42\] [http://winnie.kuis.kyoto-u.ac.jp/members/okuno/Public/IROS-WSRME-2010-Mizumoto.pdf](http://winnie.kuis.kyoto-u.ac.jp/members/okuno/Public/IROS-WSRME-2010-Mizumoto.pdf)

\[43\] [https://arxiv.org/pdf/2608.07376](https://arxiv.org/pdf/2608.07376)

\[44\] [https://boblsturm.github.io/aimusic2020/papers/CSMC\_\_MuMe\_2020\_paper\_17.pdf](https://boblsturm.github.io/aimusic2020/papers/CSMC__MuMe_2020_paper_17.pdf)

\[45\] [https://www.researchgate.net/publication/270056245\_A\_Turing\_Test\_for\_Musical\_Intelligence](https://www.researchgate.net/publication/270056245_A_Turing_Test_for_Musical_Intelligence)

\[46\] [https://arxiv.org/pdf/2504.14071v1](https://arxiv.org/pdf/2504.14071v1)

\[47\] [https://arxiv.org/html/2610.34694v1](https://arxiv.org/html/2610.34694v1)

\[48\] [https://github.com/POZAlabs/ComMU-code](https://github.com/POZAlabs/ComMU-code)

\[49\] [https://github.com/Data-Science-Community-SRM/Rhythm-Generator/blob/main/README.MD](https://github.com/Data-Science-Community-SRM/Rhythm-Generator/blob/main/README.MD)

\[50\] [https://github.com/keshavbhandari/improvnet\_2](https://github.com/keshavbhandari/improvnet_2)

\[51\] [https://ieeexplore.ieee.org/document/1030094](https://ieeexplore.ieee.org/document/1030094)

\[52\] [https://link.springer.com/chapter/10.1007/3-540-46084-5\_47](https://link.springer.com/chapter/10.1007/3-540-46084-5_47)

\[53\] [https://github.com/pycsham/BluesSoloGenerator](https://github.com/pycsham/BluesSoloGenerator)

\[54\] [https://github.com/superoven/MIDI-Generator](https://github.com/superoven/MIDI-Generator)

\[55\] [https://github.com/medyassinekhlif/musicGen/blob/main/README.md](https://github.com/medyassinekhlif/musicGen/blob/main/README.md)

\[56\] [https://docdrop.org/download\_annotation\_doc/Iyer---2002---Embodied-mind-situated-recognition-and-express-7d640.pdf](https://docdrop.org/download_annotation_doc/Iyer---2002---Embodied-mind-situated-recognition-and-express-7d640.pdf)

\[57\] [https://dave-foster.github.io/filosax/](https://dave-foster.github.io/filosax/)

\[58\] [https://pnlong.github.io/jazzsamba-demo/](https://pnlong.github.io/jazzsamba-demo/)

\[59\] [https://magenta.tensorflow.org/datasets/groove](https://magenta.tensorflow.org/datasets/groove)

\[60\] [https://magenta.tensorflow.org/datasets/e-gmd](https://magenta.tensorflow.org/datasets/e-gmd)

\[61\] [https://github.com/HuwCheston/Jazz-Trio-Database](https://github.com/HuwCheston/Jazz-Trio-Database)

\[62\] [https://www.mellowood.ca/mma/](https://www.mellowood.ca/mma/)

\[63\] [https://mtg.github.io/saraga/](https://mtg.github.io/saraga/)

\[64\] [https://repositori.upf.edu/server/api/core/bitstreams/57c9672f-95f5-438f-8d6b-a193155a325a/content](https://repositori.upf.edu/server/api/core/bitstreams/57c9672f-95f5-438f-8d6b-a193155a325a/content)

\[65\] [https://www.jazzbooks.com/mm5/samples/V05ES.pdf](https://www.jazzbooks.com/mm5/samples/V05ES.pdf)

\[66\] [https://jazzomat.hfm-weimar.de/download/downloads/wjazzd.db](https://jazzomat.hfm-weimar.de/download/downloads/wjazzd.db)

\[67\] [https://github.com/DCMLab/JazzHarmonyTreebank](https://github.com/DCMLab/JazzHarmonyTreebank)
