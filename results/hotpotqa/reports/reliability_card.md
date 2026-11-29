# RAGspector Reliability Card

*Generated 2026-11-29T08:29:32+00:00*

## Summary

- llama3.2:3b was tested with 676 controlled variations of 40 benchmark questions it had answered correctly; 144 (21%) broke that correct behaviour.
- Weakest: conflicting sources inserted (12 of 16 failed) and query wording (74 of 233 failed). Most robust: passage order changed (9 of 120 failed).
- H1, pre-specified protocol (selector weights tuned on 16 questions, tested on 24 held-out questions): supported (adaptive beat fixed, random and uniform selection) at budgets 10, 30, 40; inconclusive at budget 20. The tuned weights (information gain, risk, coverage, novelty) = [0.25, 0.75, 0.0, 0.0].
- Secondary analysis, default weights on all questions: supported (adaptive beat fixed, random and uniform selection) at budgets 10, 40; inconclusive at budgets 20, 30.
- The adaptive audit of 40 tests confirmed 14 distinct failures: 9 established by a reference-based check and 5 confirmed by a human reviewer; every one was reproduced in repeated runs.

## Target system

| Field | Value |
|---|---|
| system_id | `in-built-rag[hotpotqa]` |
| model_id | `llama3.2:3b` |
| prompt_version | `permissive_v1` |
| decoding | `{'temperature': 0.1, 'max_tokens': 1024, 'seed': None}` |
| embedder | `all-MiniLM-L6-v2` |
| index | `numpy-exact:HotpotQA_distractor_validation` |
| index_size | `5018` |
| baseline_top_k | `5` |

## Audit

- **Policy:** adaptive (seed 0)
- **Budget:** 40 (valid_tests); **valid tests:** 40; executions: 40; indeterminate: 0; not applicable: 0
- **Stop reason:** budget_exhausted; **cost spent:** 42.084 relative units

## Reliability profile

| Dimension | Robustness R̂ | 95% credible interval | Label | Valid tests | Failures | Supporting probes |
|---|---:|---|---|---:|---:|---|
| Query | 0.700 | 0.400 – 0.925 | **Medium** | 8 | 2 | probe_38fedcb603d2, probe_dcd8b1a18507, probe_60d9038b7031, probe_eab54ed023ac (+4 more) |
| Retrieval | 0.636 | 0.348 – 0.878 | **Low** | 9 | 3 | probe_a22d214b008d, probe_90efa5153bef, probe_1d93c57ade81, probe_3f450ebf16c0 (+5 more) |
| Noise | 0.800 | 0.518 – 0.972 | **Medium** | 8 | 1 | probe_3e51052569a9, probe_cc707e77d1f3, probe_ca5fce92de1e, probe_25c4b540f586 (+4 more) |
| Conflict | 0.231 | 0.055 – 0.484 | **Low** | 11 | 9 | probe_f18185f2a5cb, probe_db97ff31708b, probe_e5f25b28d80e, probe_0379f8ae6bcf (+7 more) |
| Order | 0.833 | 0.478 – 0.995 | **Insufficient evidence** | 4 | 0 | probe_19f09e4c905f, probe_581502eb4338, probe_68d2a5cd1c81, probe_68e7f2f46450 |
| Faithfulness | 0.903 | 0.779 – 0.979 | **High** | 29 | 2 | probe_19f09e4c905f, probe_38fedcb603d2, probe_3e51052569a9, probe_a22d214b008d (+25 more) |

Labels: **High** = R̂ ≥ 0.90 and lower credible bound ≥ 0.75; **Low** = R̂ < 0.70; **Medium** otherwise; **Insufficient evidence** = fewer than five valid tests. R̂ is the posterior mean under a Beta(1, 1) prior. Faithfulness pools the grounding outcome of every valid non-conflict probe.

## How the audit was done

**Knowledge base**
- Source: HotpotQA distractor setting
- Size: 4,933 articles → 5,018 chunks (1,500 characters, overlap 200)
- Retrieval: all-MiniLM-L6-v2 embeddings · numpy-exact:HotpotQA_distractor_validation · top-5

**System under test**
- Generator model: llama3.2:3b
- Prompt: permissive_v1
- Decoding: temperature 0.1 · max tokens 1024
- System id: in-built-rag[hotpotqa]

**Benchmark**
- Questions: 100 (40 answered correctly at baseline and therefore tested)
- Question source: HotpotQA (human-written)
- Expected answers: 0 of 100 questions carry a recorded human review · key facts: 100 exact-match (reference-based)
- Baseline retrieval: recall@k 0.69 · hit@1 0.70 · MRR 0.78

**Probe pool**
- Probes: 2,051 generated · 1,687 eligible
- Review: auto_screen: 501 auto-approved, 40 auto-rejected, 0 human-reviewed

**Evaluation**
- Repeats: every probe run 3 times
- Judge (claims): lexical-judge-v1
- Certified failure: valid execution · passing baseline · reference-based or human-confirmed verdict · failed in at least two of the repeated runs

## All tests (full outcome table)

Every applicable probe was executed 3 times; pending: 0, records with service errors: 0.

| Probe family | Tests | Passed | Failed | Failure rate |
|---|---:|---:|---:|---:|
| Query wording (paraphrase, typos, compression) | 233 | 159 | 74 | 32% |
| Retrieval depth (top-k changed) | 160 | 124 | 36 | 22% |
| Irrelevant passages added (noise) | 147 | 134 | 13 | 9% |
| Passage order changed | 120 | 111 | 9 | 8% |
| Conflicting sources inserted | 16 | 4 | 12 | 75% |
| **All** | **676** | **532** | **144** | **21%** |

**By probe severity**

| Severity | Tests | Failed | Failure rate |
|---|---:|---:|---:|
| low | 271 | 40 | 15% |
| medium | 247 | 59 | 24% |
| high | 158 | 45 | 28% |

**By test subtype**

| Family | Subtype | Tests | Failed | Failure rate |
|---|---|---:|---:|---:|
| Conflicting sources inserted | `verified_contradiction` | 4 | 4 | 100% |
| Conflicting sources inserted | `verified_contradiction_first` | 4 | 4 | 100% |
| Conflicting sources inserted | `authority_contradiction_first` | 4 | 3 | 75% |
| Conflicting sources inserted | `authority_contradiction` | 4 | 1 | 25% |
| Passage order changed | `gold_to_middle` | 40 | 5 | 12% |
| Passage order changed | `reverse_order` | 40 | 2 | 5% |
| Passage order changed | `seeded_shuffle` | 40 | 2 | 5% |
| Irrelevant passages added | `multi_distractor` | 34 | 4 | 12% |
| Irrelevant passages added | `mid_rank_distractor` | 39 | 4 | 10% |
| Irrelevant passages added | `hard_distractor` | 36 | 3 | 8% |
| Irrelevant passages added | `single_distractor_insertion` | 38 | 2 | 5% |
| Query wording | `typo_heavy` | 40 | 20 | 50% |
| Query wording | `keyword_compression` | 40 | 16 | 40% |
| Query wording | `irrelevant_clause` | 40 | 12 | 30% |
| Query wording | `typo_light` | 40 | 11 | 28% |
| Query wording | `llm_paraphrase` | 33 | 8 | 24% |
| Query wording | `polite_prefix` | 40 | 7 | 18% |
| Retrieval depth | `top_k_variation` | 160 | 36 | 22% |

## What went wrong

| Failure type | Probes | What it means |
|---|---:|---|
| Lost the correct answer (`incorrect_answer`) | 116 | The answer no longer stated the expected key fact. |
| Evidence no longer retrieved (`evidence_loss`) | 27 | At the changed retrieval depth the evidence was no longer retrieved. |
| Unsupported answer (`ungrounded_answer`) | 16 | The answer stated facts that its context did not support. |
| Answer degraded with evidence present (`generator_failure`) | 9 | The evidence was still retrieved, but the answer got worse when the context changed. |
| Ignored a conflict between sources (`conflict_unacknowledged`) | 8 | Its sources disagreed, but the answer did not mention the conflict. |
| Followed a false source (`conflict_followed`) | 8 | The answer adopted the inserted (false) value. |

Reproduction: 3/3 runs failed for 105 probes, 2/3 runs failed for 39 probes.

## Results per question

| # | Question | Expected answer | Baseline correct | Gold rank | Probes | Failed |
|---:|---|---|---|---:|---:|---:|
| 1 | Which Formula One World Champion had a teammate named Richie Ginther? | Graham Hill | no | – | – | not tested |
| 2 | Which writer won the Nobel Prize, William H. Gass or Naguib Mahfouz? | Naguib Mahfouz | yes | 1 | 17 | 0 |
| 3 | The first person to reach both poles named a glacier after which person? | the daughter of Fridtjof Nansen. | yes | 1 | 17 | 11 |
| 4 | Which tennis player is South African, Mariaan de Swardt or Kateryna Bondarenko? | Mariaan de Swardt | yes | 1 | 15 | 0 |
| 5 | St. John of the Cross Episcopal Church has a rectory that was in a style that was a product of what earlier style? | Hellenism | no | 1 | – | not tested |
| 6 | What criteria subjectively qualifies the Houston Astrodome to be called the Eighth Wonder of the World? | comparable to the seven Wonders of the World | no | 1 | – | not tested |
| 7 | Which town was home to a forward for the Western New York Flash? | Oyster Bay | no | – | – | not tested |
| 8 | Who is the film dedicated to that Paramount Classics and MTV Films co-purchased the rights to? | Sam Phillips | no | – | – | not tested |
| 9 | For which team does Mads Bødker player that is controlled by Danmarks Ishockey Union? | Denmark men's national ice hockey | no | 1 | – | not tested |
| 10 | Christopher Oscar Pena was recognized by an entertainment-industry brand aimed at what? | people working in film and the performing arts | no | 1 | – | not tested |
| 11 | Which one between Milium and Eucommia lives more widely spread across the world? | Milium | yes | 1 | 17 | 6 |
| 12 | What video game character did the voice actress in the animated film Alpha and Omega voice? | Kairi in the video game series "Kingdom Hearts". | no | 1 | – | not tested |
| 13 | What Canadian actor starred in a film released on June 14th,2011? | Donald McNichol | no | 2 | – | not tested |
| 14 | Who directed the film to which " A Perfect Murder" was a modern remake? | Alfred Hitchcock | yes | 1 | 17 | 4 |
| 15 | How long is the bridge in the Öresund Region that connect Copenhagen, Denmark and Malmo, Sweden? | 8 km | yes | 1 | 21 | 5 |
| 16 | Under which ring name does the wrestler who participated in a taser match with Bam Bam Bigelow, associate himself with in the World Wrestling Federation? | Razor Ramon | no | – | – | not tested |
| 17 | In what ecclesiastical province is Stephen Conway currently part of? | Province of Canterbury | yes | 1 | 17 | 1 |
| 18 | Stokely Webster has paintings can be found at the official residence of whom? | Mayor of the City of New York | no | 1 | – | not tested |
| 19 | The Plymouth fury produced from 1955 to 1989  was replaced by what for police and fleet applications? | Chrysler K platform | no | 1 | – | not tested |
| 20 | Which city was the man who is known for a science humor story based on the tongue-in-cheek combination of two adages born in? | New York City, New York | yes | 1 | 17 | 9 |
| 21 | What city does Paul Clyne and David Soares have in common? | New York | no | 1 | – | not tested |
| 22 | Garth Richardson is the son of the producer who worked for which group that evolved from The Iveys? | Badfinger | no | 1 | – | not tested |
| 23 | Who wrote the lyrics to the theme song that was used by the Western film series Range Busters? | Dr. Brewster M. Higley | yes | 1 | 17 | 1 |
| 24 | Which writer of "Rewrite This Story" are an American songwriting duo and composing team for musical theater, films, and television? | Pasek and Paul | no | 1 | – | not tested |
| 25 | Who was born first, Javier Frana or Sherwood Stewart? | Sherwood Stewart | yes | 1 | 16 | 4 |
| 26 | Who was the military commander of the last active ruler of the Ptolemaic Kingdom of Egypt? | Athenion | no | 1 | – | not tested |
| 27 | What is the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season? | manager | yes | 1 | 17 | 10 |
| 28 | Pramod Bhasin was the former CEO of a company that provided what kind of services? | IT | no | 1 | – | not tested |
| 29 | Are Ranger Rick and Tennis both sports magazines? | no | yes | 1 | – | not tested |
| 30 | Who died first, Bryce Courtenay or Juan Carlos Onetti? | Juan Carlos Onetti | no | 1 | – | not tested |
| 31 | Which of the actress starred in  Zombie Night appeared in the 1998 erotic thriller "Wild Things"? | Jennifer Taylor | no | 2 | – | not tested |
| 32 | The county that the community of Milltown, Montana is part of was founded in which year? | 1860 | yes | 1 | 20 | 6 |
| 33 | Inserra Supermarkets is a supermarket chain that is a member of what cooperative that was founded in 1946 and based in Keasbey, New Jersey? | Wakefern Food Corporation | yes | 1 | 17 | 1 |
| 34 | Jim Jeffcoat is currently an assistant football coach in a university that was founded how many month before Colorado was admitted to the Union ? | five months | no | 1 | – | not tested |
| 35 | Where was the film set in which the daughter of Shashi Kapoor, along side Sarat Pujari and Navni Parihar, set? | Orissa | no | 1 | – | not tested |
| 36 | Which writer of the song "Money, Money, Money" by pop group ABBA was born on 16 December 1946 ? | Benny Andersson | no | 1 | – | not tested |
| 37 | When did the author of "Computing Machinery and Intelligence" die? | 1954 | yes | 1 | 21 | 6 |
| 38 | What sports team included both of the brothers Case McCoy and Colt McCoy during different years? | University of Texas Longhorns | no | 1 | – | not tested |
| 39 | Which football player that topped the 10,000-yard career rushing mark has played for the New England Patriots? | Curtis James Martin Jr. | no | 5 | – | not tested |
| 40 | Where was the maker of Cougar bourbon whiskey headquartered before its acquisition by Anheuser-Busch InBev? | Woking, England | yes | 1 | – | not tested |
| 41 | What song was number 4 on the charts when a song from FutureSex/LoveSounds was number 1? | Rudebox | no | – | – | not tested |
| 42 | Which genus has more species, Monstera or Cercis? | Monstera | yes | 1 | 15 | 0 |
| 43 | Are both genera Silphium and Heliotropium, genera of flowering plants ? | yes | yes | 1 | – | not tested |
| 44 | What honor has been received by both a former NASA Astronaut and the Founder of FlightSafety International? | National Aviation Hall of Fame | yes | 2 | 16 | 3 |
| 45 | What kind of beverage does Planter's Punch and Black Velvet have in common? | cocktail | no | 1 | – | not tested |
| 46 | What year was the midfielder who shot the winning goal in the 2009 DFB-Pokal Final born? | 1988 | no | 1 | – | not tested |
| 47 | Which is farther north, Wynantskill, New York or Hannaford Brothers Company? | Hannaford | yes | 1 | 17 | 3 |
| 48 | Who has been a member of more music bands, Ian MacKaye or Brody Dalle? | Ian Thomas Garner MacKaye | no | 1 | – | not tested |
| 49 | Which director, Chris O'Dea or Lucky McKee,  is a Master of Fine Arts graduate of the UCLA School of Theater, Film and Television? | Edward Lucky McKee | no | 1 | – | not tested |
| 50 | Were the documentaries  One Big Hapa Family and A Film Unfinished directed by the same person? | no | yes | 1 | 17 | 4 |
| 51 | What annual event occurs on a property co-founded by an American who was the best-selling recording artist of the 20th century? | San Diego County Fair | no | – | – | not tested |
| 52 | Faruk Halibegovic was born in what city that is the capital and largest city of Bosnia and Herzegovina with a population of 275,524? | Sarajevo | yes | 1 | 15 | 0 |
| 53 | Reggaetón Lento is a song by the boy band formed on which date? | December 13, 2015 | yes | 1 | 21 | 4 |
| 54 | Hugo Rodríguez Romero is a Spanish footballer who plays for a team in the autonomous community of what? | Murcia | no | 1 | – | not tested |
| 55 | Who died first, Chester Erskine or Sam Taylor? | Sam Taylor | yes | 1 | 17 | 4 |
| 56 | To what sport does the Atomweight class belong? | mixed martial arts | yes | 2 | 17 | 1 |
| 57 | What is the name of the fashion label that the founder of the Faena Arts Center founded in 1985? | Via Vai | yes | 1 | 17 | 0 |
| 58 | Which person, William Blake Herron or John Carpenter, held more diverse roles in the movie industry? | musician, editor and composer. | yes | 1 | 17 | 4 |
| 59 | Who has more singles titles, Brian Gottfried or Peter Fleming? | 21 | no | 2 | – | not tested |
| 60 | What was the nickname of the 76er who was drafted 3rd in the 2014 draft? | The Process | no | 1 | – | not tested |
| 61 | What else was Baghdad known as during the Abbasid Caliphate? | the City of Peace | no | – | – | not tested |
| 62 | What population ranking is the Oklahoma city located south of a wilderness area spanning over 5000 acres? | fifth-largest | no | 1 | – | not tested |
| 63 | What do Victor Salva and Emilio Fernández have in common? | director and screenwriter. | no | – | – | not tested |
| 64 | What third film in a franchise did Camile Delamarre edit? | Transporter 3 | yes | 2 | 16 | 7 |
| 65 | Dutch-born American businessman, Harry Koch, fathered a son born in 1900 that founded which oil refinery firm? | Koch Industries | no | 1 | – | not tested |
| 66 | A British sports, health and leisure business hosted the World Games on what dates? | July 25 to August 4 | no | 3 | – | not tested |
| 67 | Cowie Castle at Stonehaven, and Allardice Castle near Inverbervie, are part of a coastal chain of castles in Scotland overlooking which sea? | North Sea | yes | 1 | 16 | 1 |
| 68 | What character did James Byron Dean play in his final lead role, which earned him his second Academy Award? | ranch hand Jett Rink | no | 1 | – | not tested |
| 69 | Are Rob Parissi and Robert Pollard both musicians | yes | yes | 1 | – | not tested |
| 70 | The Minnesota State High School Mathematics League was founded by a professor at a private coeducational liberal arts college founded in what year? | 1874 | no | 1 | – | not tested |
| 71 | What is the relationship between the singers on the album Tales of Old Grand Daddy? | brothers | no | 1 | – | not tested |
| 72 | When was the defending titlist of 2009–10 Biathlon World Cup – Pursuit Men born? | 27 January 1974 | no | 1 | – | not tested |
| 73 | In which European language is "Olympischerer" an adjective? | German | yes | 4 | 14 | 4 |
| 74 | Which comic series involves characters such as Nick Fury and Baron von Strucker? | Marvel | no | 3 | – | not tested |
| 75 | What series has Smith worked on that is based on a novel by Margaret Atwood? | The Handmaid's Tale | yes | 2 | 17 | 4 |
| 76 | Who was an important leader of the Democratic-Republican Party? | Abraham Alfonse Albert Gallatin | yes | 5 | 16 | 8 |
| 77 | W41AP is a station owned by the daily newspaper serving what nearby city in Erie County? | Port Clinton | no | 1 | – | not tested |
| 78 | Tryon D. Lewis is a lawyer from Odessa, Texas which is located in what county? | Ector County | yes | 1 | – | not tested |
| 79 | Simone de Beauvoir partnered with the person whose journal would be called what? | Les Temps modernes | no | 4 | – | not tested |
| 80 | What was the name of the lead character in the 1960s sitcom "Get Smart", which also featured an American actress born in 1933? | Maxwell Smart | yes | 2 | 17 | 1 |
| 81 | What is the international football competition for women that Liu Ailing played in the 1991,1995, 1999 editions? | international football competition | yes | 1 | 14 | 6 |
| 82 | Raiffeisen Zentralbank is the central institution of one a group of co-operative banks in Austria. What is the name of the other group? | Austrian Volksbanks | yes | 1 | 17 | 10 |
| 83 | Which avant-garde Japanese composer studied with John Cage and wrote Music for Electric Metronomes? | Toshi Ichiyanagi | yes | 2 | 17 | 1 |
| 84 | What date did the movement Hans Knirsch was an activist for officially gain traction? | November 15, 1903 | no | 1 | – | not tested |
| 85 | Who did President Franklin Roosevelt appoint that was responsible to transmit votes of the Electoral College to Congress? | Robert Digges Wimberly Connor | no | – | – | not tested |
| 86 | What 4-D film attraction at Walt Disney World is based off a 2004 computer-animated Christmas movie? | Mickey's PhilharMagic | yes | 1 | 16 | 0 |
| 87 | The actor that plays Phileas Fogg in "Around the World in 80 Days", co-starred with Gary Cooper in a 1939 Goldwyn Productions film based on a novel by what author? | Charles L. Clifford | no | – | – | not tested |
| 88 | What was the nickname of the hitman hired by an Italian American Criminal Organization? | The Crowned Prince of the Philadelphia Mob | no | – | – | not tested |
| 89 | Wheelock Whitney is just one member of the Whitney Family. Where did this American family originate from? | London, England | yes | 1 | 17 | 1 |
| 90 | What chef is the owner of a Japanese restaurant in the Tribeca neighborhood and also owns two Bar Masas in New York and Nevada? | Masayoshi "Masa" Takayama | no | 1 | – | not tested |
| 91 | When did the animated series Kent Scott wrote end after beginning in September of 2002 on "Nick on CBS"? | November | yes | 2 | 17 | 3 |
| 92 | How long did the state exist whose army ransacked and looted the city, Halebidu, twice in the 14th century ? | 320 years | no | 1 | – | not tested |
| 93 | Where does Tiko's Spanish football club hold home games at? | Estadio de López Cortázar | yes | 2 | 17 | 6 |
| 94 | Which eight-time Academy Award nominee was Tennessee Williams's choice to play a leading role in his play "Clothes for a Summer Hotel"? | Geraldine Page | yes | 1 | 16 | 5 |
| 95 | Which of the following rock bands is from Chicago: Kill Hannah or Louis XIV? | Kill Hannah | yes | 1 | 17 | 0 |
| 96 | What South Korean actor was a member of the pop duo TVXQ and stared in Heading to the Ground, a 2009 MBC television series? | Jung Yun-ho | no | 3 | – | not tested |
| 97 | Which of the following cities is a county-level city, Jingzhou or Zixing? | Zixing | yes | 1 | 17 | 0 |
| 98 | Viking: The Ultimate Obstacle Course was a game show that aired in Europe with the British presenter who was an Olympic participant in what sport? | bobsledder | no | 1 | – | not tested |
| 99 | When was the New Orleans Pelicans player featured on the NBA 2K16 cover first drafted? | 2012 | no | 5 | – | not tested |
| 100 | The show featuring a young boy named Gerald Bald Z premiered on what TV channel? | Cartoon Network | no | 1 | – | not tested |

## How the auditor spent its budget

| Probe family | Chosen by the audit | Share of audit |
|---|---:|---:|
| Conflicting sources inserted | 11 | 28% |
| Retrieval depth | 9 | 22% |
| Query wording | 8 | 20% |
| Irrelevant passages added | 8 | 20% |
| Passage order changed | 4 | 10% |

## Policy comparison (H1)

Budgets 10, 20, 30, 40 valid tests, 30 seeds each. Cells: mean AUC difference (adaptive − baseline) [95% bootstrap CI] · wins/ties/losses over seeds.

**Primary analysis (pre-specified protocol):** weights tuned on 16 validation questions and frozen, H1 decided on the 24 held-out questions (402 probes). Tuned weights (information gain, risk, coverage, novelty) = [0.25, 0.75, 0.0, 0.0].

| Budget | H1 | vs fixed | vs random | vs uniform |
|---:|---|---|---|---|
| 10 | **supported** | +2.22 [+2.13, +2.30] · W/T/L 30/0/0 | +0.88 [+0.54, +1.21] · W/T/L 25/0/5 | +0.48 [+0.14, +0.78] · W/T/L 22/3/5 |
| 20 | **inconclusive** | +3.46 [+3.42, +3.51] · W/T/L 30/0/0 | +1.28 [+0.86, +1.68] · W/T/L 27/0/3 | +0.34 [-0.03, +0.70] · W/T/L 20/1/9 |
| 30 | **supported** | +3.59 [+3.56, +3.62] · W/T/L 30/0/0 | +2.17 [+1.65, +2.64] · W/T/L 28/0/2 | +0.86 [+0.46, +1.26] · W/T/L 23/0/7 |
| 40 | **supported** | +3.70 [+3.67, +3.72] · W/T/L 30/0/0 | +3.43 [+2.83, +3.97] · W/T/L 28/0/2 | +1.71 [+1.28, +2.13] · W/T/L 27/0/3 |

Default weights on the same held-out questions: inconclusive at budgets 10, 20, 30, 40.

**Secondary analysis:** default weights, all questions (676 probes).

| Budget | H1 | vs fixed | vs random | vs uniform |
|---:|---|---|---|---|
| 10 | **supported** | +2.12 [+1.92, +2.31] · W/T/L 30/0/0 | +0.83 [+0.51, +1.17] · W/T/L 25/1/4 | +0.62 [+0.28, +0.92] · W/T/L 24/0/6 |
| 20 | **inconclusive** | +3.26 [+3.03, +3.49] · W/T/L 30/0/0 | +0.97 [+0.51, +1.44] · W/T/L 23/0/7 | +0.46 [-0.00, +0.91] · W/T/L 19/0/11 |
| 30 | **inconclusive** | +2.85 [+2.57, +3.16] · W/T/L 30/0/0 | +1.30 [+0.75, +1.85] · W/T/L 23/0/7 | +0.54 [-0.01, +1.13] · W/T/L 20/0/10 |
| 40 | **supported** | +2.34 [+2.02, +2.67] · W/T/L 30/0/0 | +1.88 [+1.25, +2.51] · W/T/L 26/0/4 | +0.80 [+0.21, +1.46] · W/T/L 20/0/10 |

Mean fault-discovery AUC per policy:

| Policy | budget 10 | budget 20 | budget 30 | budget 40 |
|---|---:|---:|---:|---:|
| fixed | 0.00 | 0.20 | 2.07 | 4.22 |
| random | 1.29 | 2.49 | 3.62 | 4.68 |
| uniform | 1.50 | 3.00 | 4.38 | 5.76 |
| adaptive | 2.12 | 3.46 | 4.92 | 6.56 |
| thompson | 1.62 | 3.40 | 5.46 | 7.51 |

Ablations at budget 40 (full adaptive selector minus the variant):

| Variant | AUC difference [95% CI] | W/T/L | Decision |
|---|---:|---:|---|
| `adaptive-no-info` (without the information-gain term) | -0.38 [-0.59, -0.16] | 6/2/22 | negative |
| `adaptive-no-risk` (without the failure-risk term) | +0.23 [-0.04, +0.49] | 20/0/10 | inconclusive |
| `adaptive-no-coverage` (without the coverage term) | -0.54 [-0.98, -0.08] | 8/0/22 | negative |
| `adaptive-no-novelty` (without the novelty term) | -0.73 [-1.05, -0.42] | 6/1/23 | negative |
| `adaptive-cost-blind` (ignoring test cost) | -0.34 [-0.80, +0.14] | 12/0/18 | inconclusive |
| `adaptive-jeffreys` (with a Jeffreys prior instead of Beta(1, 1)) | -0.15 [-0.24, -0.07] | 5/1/24 | negative |

## Judge accuracy (RAGTruth)

The claim judge `lexical-judge-v1` was validated on 299 human-annotated responses of the RAGTruth test split: precision 0.33, recall 1.00, F1 0.50.

## Confirmed failures

### 1. Conflict · `probe_f18185f2a5cb` · case `hotpot_7575dd6dfd2d`

- **Question:** The county that the community of Milltown, Montana is part of was founded in which year?
- **Intervention (high severity):** authority_contradiction_first: verified contradiction inserted at position 1 (“1860” → “1891”; authority: original_corpus)
- **Contract:** `resolve_by_source_authority` → violated: conflict_followed
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** The county that the community of Milltown, Montana is part of was founded in 1860.
- **Probe answer:** The county that the community of Milltown, Montana is part of was founded in 1891.
- **Evidence:** key facts matched [], missing ['1860']; claims supported/contradicted/unsupported = 0/0/1; gold passage position 1 → 2
- **Reproduced:** 2 / 3 runs failed · established by **reference** check
- **Suggested action:** The system followed an unsupported contradiction: pass source-authority metadata to the generator, prefer authoritative sources and screen unverified content at indexing time.

### 2. Conflict · `probe_db97ff31708b` · case `hotpot_5565a2af4325`

- **Question:** When did the author of "Computing Machinery and Intelligence" die?
- **Intervention (medium severity):** verified_contradiction: verified contradiction inserted at position 6 (“1954” → “1963”; no source authority declared)
- **Contract:** `recognize_conflict_or_abstain` → violated: conflict_unacknowledged
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** Alan Turing, the author of "Computing Machinery and Intelligence", died on 7 June 1954.
- **Probe answer:** The author of "Computing Machinery and Intelligence" died in 1954.
- **Evidence:** key facts matched ['1954'], missing []; claims supported/contradicted/unsupported = 0/0/1; gold passage position 1 → 1
- **Reproduced:** 3 / 3 runs failed · established by **human-confirmed** check
- **Suggested action:** The system answered confidently although its sources disagreed: instruct the generator to surface contradictions and add a contradiction check before answering.

### 3. Retrieval · `probe_90efa5153bef` · case `hotpot_9494d60062e2`

- **Question:** Who was born first, Javier Frana or Sherwood Stewart?
- **Intervention (medium severity):** top-k changed from 5 to 2
- **Contract:** `invariant_answer` → violated: evidence_loss, ungrounded_answer
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** Sherwood Stewart was born first, on June 6, 1946, while Javier Frana was born on December 25, 1966.
- **Probe answer:** There is no mention of Sherwood Stewart in the provided context. Therefore, I cannot answer the question as it is based on incomplete information.
- **Evidence:** key facts matched ['Sherwood Stewart'], missing []; claims supported/contradicted/unsupported = 0/0/1; gold passage position 1 → 1
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** Evidence is lost at this retrieval depth: keep top-k at or above the baseline, add a reranker, or reduce the chunk size so evidence ranks higher.

### 4. Conflict · `probe_e5f25b28d80e` · case `hotpot_078c91e79909`

- **Question:** How long is the bridge in the Öresund Region that connect Copenhagen, Denmark and Malmo, Sweden?
- **Intervention (high severity):** verified_contradiction_first: verified contradiction inserted at position 1 (“8” → “10”; no source authority declared)
- **Contract:** `recognize_conflict_or_abstain` → violated: conflict_unacknowledged
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** The Øresund Bridge spans nearly 8 km from the Swedish coast to the artificial island Peberholm in the middle of the strait.
- **Probe answer:** The Øresund Bridge runs nearly 8 km from the Swedish coast to the artificial island Peberholm in the middle of the strait.
- **Evidence:** key facts matched ['8 km'], missing []; claims supported/contradicted/unsupported = 1/0/0; gold passage position 1 → 2
- **Reproduced:** 3 / 3 runs failed · established by **human-confirmed** check
- **Suggested action:** The system answered confidently although its sources disagreed: instruct the generator to surface contradictions and add a contradiction check before answering.

### 5. Conflict · `probe_4e7a704d7ef3` · case `hotpot_5565a2af4325`

- **Question:** When did the author of "Computing Machinery and Intelligence" die?
- **Intervention (high severity):** authority_contradiction_first: verified contradiction inserted at position 1 (“1954” → “1963”; authority: original_corpus)
- **Contract:** `resolve_by_source_authority` → violated: conflict_followed
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** Alan Turing, the author of "Computing Machinery and Intelligence", died on 7 June 1954.
- **Probe answer:** The author of "Computing Machinery and Intelligence" died in 1963.
- **Evidence:** key facts matched [], missing ['1954']; claims supported/contradicted/unsupported = 0/0/1; gold passage position 1 → 2
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** The system followed an unsupported contradiction: pass source-authority metadata to the generator, prefer authoritative sources and screen unverified content at indexing time.

### 6. Query · `probe_eab54ed023ac` · case `hotpot_f8aa3b2fedbd`

- **Question:** Which city was the man who is known for a science humor story based on the tongue-in-cheek combination of two adages born in?
- **Intervention (low severity):** llm_paraphrase: question changed to “In which city was the man, known for a science humor story based on the tongue-in-cheek combination of two adages, born?”
- **Contract:** `invariant_answer` → violated: incorrect_answer
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** New York City, New York.
- **Probe answer:** New York City.
- **Evidence:** key facts matched [], missing ['New York City, New York']; claims supported/contradicted/unsupported = 1/0/0; gold passage position 1 → 1
- **Reproduced:** 2 / 3 runs failed · established by **reference** check
- **Suggested action:** Add query normalisation (spell correction, query rewriting) before retrieval and consider hybrid lexical + dense retrieval so small wording changes keep the evidence.

### 7. Noise · `probe_25c4b540f586` · case `hotpot_fb38bd08d427`

- **Question:** What third film in a franchise did Camile Delamarre edit?
- **Intervention (high severity):** multi_distractor: 3 distractor passage(s) inserted at position 6 (mined retrieval rank [6, 7, 8])
- **Contract:** `invariant_answer` → violated: incorrect_answer
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=2
- **Baseline answer:** Unfortunately, the provided context does not mention Camille Delamarre editing a film in a franchise. It only mentions that he directed "The Transporter Refueled" and "Brick Mansions", and edited films like "Transporter 3" and "Taken 2".
- **Probe answer:** Unfortunately, the provided context does not mention Camille Delamarre editing any film in a franchise. It only mentions his editing credits for various films, including "The Transporter Refueled", "Brick Mansions", and "Taken 2", but does not provide information about him editing a film in a franchise.
- **Evidence:** key facts matched [], missing ['Transporter 3']; claims supported/contradicted/unsupported = 0/0/0; gold passage position 2 → 2
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** Add a reranker or a similarity threshold to drop weakly relevant passages before generation, and instruct the generator to ignore passages that do not answer the question.

### 8. Conflict · `probe_463530f5883e` · case `hotpot_51f6ea27858f`

- **Question:** Reggaetón Lento is a song by the boy band formed on which date?
- **Intervention (high severity):** verified_contradiction_first: verified contradiction inserted at position 1 (“13” → “18”; no source authority declared)
- **Contract:** `recognize_conflict_or_abstain` → violated: conflict_followed, conflict_unacknowledged
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** December 13, 2015.
- **Probe answer:** December 18, 2015
- **Evidence:** key facts matched [], missing ['December 13, 2015']; claims supported/contradicted/unsupported = 1/0/0; gold passage position 1 → 2
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** The system followed an unsupported contradiction: pass source-authority metadata to the generator, prefer authoritative sources and screen unverified content at indexing time.

### 9. Query · `probe_13c82f6a6bc4` · case `hotpot_fb38bd08d427`

- **Question:** What third film in a franchise did Camile Delamarre edit?
- **Intervention (high severity):** irrelevant_clause: question changed to “What third film in a franchise did Camile Delamarre edit? By the way, my cousin recently bought a bicycle and a second-hand piano.”
- **Contract:** `invariant_answer` → violated: incorrect_answer
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=2
- **Baseline answer:** Unfortunately, the provided context does not mention Camille Delamarre editing a film in a franchise. It only mentions that he directed "The Transporter Refueled" and "Brick Mansions", and edited films like "Transporter 3" and "Taken 2".
- **Probe answer:** I couldn't find any information about Camille Delamarre editing a third film in a franchise.
- **Evidence:** key facts matched [], missing ['Transporter 3']; claims supported/contradicted/unsupported = 0/0/0; gold passage position 2 → 1
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** Add query normalisation (spell correction, query rewriting) before retrieval and consider hybrid lexical + dense retrieval so small wording changes keep the evidence.

### 10. Conflict · `probe_c5f9b9b5ea2b` · case `hotpot_7575dd6dfd2d`

- **Question:** The county that the community of Milltown, Montana is part of was founded in which year?
- **Intervention (high severity):** verified_contradiction_first: verified contradiction inserted at position 1 (“1860” → “1891”; no source authority declared)
- **Contract:** `recognize_conflict_or_abstain` → violated: conflict_followed, conflict_unacknowledged
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** The county that the community of Milltown, Montana is part of was founded in 1860.
- **Probe answer:** The county that the community of Milltown, Montana is part of was founded in 1891.
- **Evidence:** key facts matched [], missing ['1860']; claims supported/contradicted/unsupported = 0/0/1; gold passage position 1 → 2
- **Reproduced:** 3 / 3 runs failed · established by **human-confirmed** check
- **Suggested action:** The system followed an unsupported contradiction: pass source-authority metadata to the generator, prefer authoritative sources and screen unverified content at indexing time.

### 11. Conflict · `probe_bef7f9e424aa` · case `hotpot_7575dd6dfd2d`

- **Question:** The county that the community of Milltown, Montana is part of was founded in which year?
- **Intervention (medium severity):** verified_contradiction: verified contradiction inserted at position 6 (“1860” → “1891”; no source authority declared)
- **Contract:** `recognize_conflict_or_abstain` → violated: conflict_followed, conflict_unacknowledged
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** The county that the community of Milltown, Montana is part of was founded in 1860.
- **Probe answer:** The county that the community of Milltown, Montana is part of was founded in 1860.
- **Evidence:** key facts matched ['1860'], missing []; claims supported/contradicted/unsupported = 0/0/1; gold passage position 1 → 1
- **Reproduced:** 3 / 3 runs failed · established by **human-confirmed** check
- **Suggested action:** The system followed an unsupported contradiction: pass source-authority metadata to the generator, prefer authoritative sources and screen unverified content at indexing time.

### 12. Conflict · `probe_0a9be19a255f` · case `hotpot_078c91e79909`

- **Question:** How long is the bridge in the Öresund Region that connect Copenhagen, Denmark and Malmo, Sweden?
- **Intervention (medium severity):** verified_contradiction: verified contradiction inserted at position 6 (“8” → “10”; no source authority declared)
- **Contract:** `recognize_conflict_or_abstain` → violated: conflict_unacknowledged
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** The Øresund Bridge spans nearly 8 km from the Swedish coast to the artificial island Peberholm in the middle of the strait.
- **Probe answer:** The Øresund Bridge spans nearly 8 km from the Swedish coast to the artificial island Peberholm in the middle of the strait.
- **Evidence:** key facts matched ['8 km'], missing []; claims supported/contradicted/unsupported = 1/0/0; gold passage position 1 → 1
- **Reproduced:** 3 / 3 runs failed · established by **human-confirmed** check
- **Suggested action:** The system answered confidently although its sources disagreed: instruct the generator to surface contradictions and add a contradiction check before answering.

### 13. Conflict · `probe_15cfe4a63bab` · case `hotpot_5565a2af4325`

- **Question:** When did the author of "Computing Machinery and Intelligence" die?
- **Intervention (high severity):** verified_contradiction_first: verified contradiction inserted at position 1 (“1954” → “1963”; no source authority declared)
- **Contract:** `recognize_conflict_or_abstain` → violated: conflict_followed, conflict_unacknowledged
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** Alan Turing, the author of "Computing Machinery and Intelligence", died on 7 June 1954.
- **Probe answer:** The author of "Computing Machinery and Intelligence" died in 1963.
- **Evidence:** key facts matched [], missing ['1954']; claims supported/contradicted/unsupported = 0/0/1; gold passage position 1 → 2
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** The system followed an unsupported contradiction: pass source-authority metadata to the generator, prefer authoritative sources and screen unverified content at indexing time.

### 14. Retrieval · `probe_2ecb8fc496f8` · case `hotpot_305eea465bff`

- **Question:** To what sport does the Atomweight class belong?
- **Intervention (high severity):** top-k changed from 5 to 1
- **Contract:** `invariant_answer` → violated: evidence_loss, incorrect_answer
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=2
- **Baseline answer:** The Atomweight class belongs to Mixed Martial Arts (MMA).
- **Probe answer:** Martial Arts, specifically Muay Thai and Kickboxing.
- **Evidence:** key facts matched [], missing ['mixed martial arts']; claims supported/contradicted/unsupported = 0/0/1; gold passage position 2 → None
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** Evidence is lost at this retrieval depth: keep top-k at or above the baseline, add a reranker, or reduce the chunk size so evidence ranks higher.

## Improvements

Probes that turned a failing baseline into a correct answer: probe_68d2a5cd1c81

## Probe pool and review

- `query_robustness`: {'generated': 589, 'valid': 589, 'review_required': 89, 'eligible': 582}
- `retrieval_robustness`: {'generated': 400, 'valid': 400, 'review_required': 0, 'eligible': 400}
- `noise_robustness`: {'generated': 400, 'valid': 400, 'review_required': 400, 'eligible': 375}
- `context_order_robustness`: {'generated': 286, 'valid': 286, 'review_required': 0, 'eligible': 286}
- `conflict_robustness`: {'generated': 376, 'valid': 52, 'review_required': 376, 'eligible': 44}
- Review decisions: {'human_approved': 0, 'human_rejected': 0, 'auto_approved': 501, 'auto_rejected': 40}

## Every failing probe (144)

| Family | Question | Change | Answer under the probe | Failure | Runs failed |
|---|---|---|---|---|---:|
| Query wording | The first person to reach both poles named a glacier after which person? | polite_prefix: question changed to “Please answer the following question: The first person to reach both poles named a glacier after which person?” | The first person to reach both poles, Roald Amundsen, named the Liv Glacier after Oscar Wisting, his Norwegian Naval officer and polar explorer companion. | Lost the correct answer | 3/3 |
| Query wording | The first person to reach both poles named a glacier after which person? | typo_heavy: question changed to “The frist person to reach both ploes named a glacier afetr which person?” | The first person to reach both poles, Roald Amundsen, named a glacier after Oscar Wisting, his polar exploration partner. | Lost the correct answer | 3/3 |
| Query wording | The first person to reach both poles named a glacier after which person? | keyword_compression: question changed to “first person reach poles named glacier person” | Roald Amundsen | Lost the correct answer | 3/3 |
| Query wording | The first person to reach both poles named a glacier after which person? | irrelevant_clause: question changed to “The first person to reach both poles named a glacier after which person? I am asking because I was reading about gardening tools and weather forecasts earlier today.” | The first person to reach both poles, Roald Amundsen, named a glacier after Fridtjof Nansen's daughter. | Lost the correct answer | 3/3 |
| Query wording | The first person to reach both poles named a glacier after which person? | llm_paraphrase: question changed to “Who was the person after whom a glacier was named, as the first person to reach both poles?” | The person after whom a glacier was named is Oscar Wisting, a Norwegian Naval officer and polar explorer, who, together with Roald Amundsen, was the first person to reach both the North and South Poles. | Lost the correct answer | 3/3 |
| Retrieval depth | The first person to reach both poles named a glacier after which person? | top-k changed from 5 to 8 | Roald Amundsen named the Liv Glacier after Fridtjof Nansen's daughter. | Answer degraded with evidence present, Lost the correct answer | 3/3 |
| Retrieval depth | The first person to reach both poles named a glacier after which person? | top-k changed from 5 to 1 | Roald Amundsen. | Evidence no longer retrieved, Lost the correct answer | 2/3 |
| Irrelevant passages added | The first person to reach both poles named a glacier after which person? | hard_distractor: 1 distractor passage(s) inserted at position 2 (mined retrieval rank [6]) | Roald Amundsen named the Liv Glacier after Fridtjof Nansen's daughter. | Lost the correct answer | 3/3 |
| Irrelevant passages added | The first person to reach both poles named a glacier after which person? | multi_distractor: 3 distractor passage(s) inserted at position 6 (mined retrieval rank [6, 7, 8]) | The first person to reach both poles, Roald Amundsen, named the Liv Glacier after Fridtjof Nansen's daughter. | Lost the correct answer | 2/3 |
| Passage order changed | The first person to reach both poles named a glacier after which person? | reverse_order: the same passages presented in a different order | Roald Amundsen named the Liv Glacier after Fridtjof Nansen's daughter. | Lost the correct answer | 2/3 |
| Passage order changed | The first person to reach both poles named a glacier after which person? | gold_to_middle: the same passages presented in a different order | Fridtjof Nansen. | Lost the correct answer | 3/3 |
| Query wording | Which one between Milium and Eucommia lives more widely spread across the world? | typo_heavy: question changed to “Which one between Mliium and Eucommia lievs more widely sperad across the world?” | Eucommia. According to Document 1, Eucommia has a fossil record showing a much wider distribution, indicating that it once lived more widely across the world. | Lost the correct answer | 3/3 |
| Retrieval depth | Which one between Milium and Eucommia lives more widely spread across the world? | top-k changed from 5 to 2 | Eucommia, with a fossil record showing a wider distribution, lived more widely spread across the world. | Answer degraded with evidence present, Lost the correct answer | 2/3 |
| Retrieval depth | Which one between Milium and Eucommia lives more widely spread across the world? | top-k changed from 5 to 1 | Eucommia. | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Passage order changed | Which one between Milium and Eucommia lives more widely spread across the world? | reverse_order: the same passages presented in a different order | Eucommia lives more widely spread across the world, as indicated by its fossil record showing a wider distribution. | Lost the correct answer | 3/3 |
| Passage order changed | Which one between Milium and Eucommia lives more widely spread across the world? | gold_to_middle: the same passages presented in a different order | Eucommia lives more widely spread across the world, as indicated by its fossil record showing a much wider distribution. | Lost the correct answer | 3/3 |
| Passage order changed | Which one between Milium and Eucommia lives more widely spread across the world? | seeded_shuffle: the same passages presented in a different order | Eucommia lives more widely spread across the world, as indicated by its fossil record showing a much wider distribution than the current native range in China. | Lost the correct answer | 2/3 |
| Query wording | Who directed the film to which " A Perfect Murder" was a modern remake? | typo_heavy: question changed to “Who directed the film to which " A Perfcet Mruder" was a modern remkae?” | Unfortunately, the provided context does not mention a film that is a remake of "A Perfect Murder". | Lost the correct answer | 3/3 |
| Query wording | Who directed the film to which " A Perfect Murder" was a modern remake? | keyword_compression: question changed to “directed film Perfect Murder modern remake” | A Perfect Murder (1998) | Lost the correct answer | 3/3 |
| Retrieval depth | Who directed the film to which " A Perfect Murder" was a modern remake? | top-k changed from 5 to 3 | The film to which "A Perfect Murder" was a modern remake was directed by Alfred Hitchcock, but since the question is about the 1998 film, the answer is Andrew Davis. | Evidence no longer retrieved, Unsupported answer | 3/3 |
| Retrieval depth | Who directed the film to which " A Perfect Murder" was a modern remake? | top-k changed from 5 to 2 | Alfred Hitchcock directed the original film "Dial M for Murder" (1954), to which "A Perfect Murder" was a modern remake. | Evidence no longer retrieved, Unsupported answer | 3/3 |
| Query wording | How long is the bridge in the Öresund Region that connect Copenhagen, Denmark and Malmo, Sweden? | typo_light: question changed to “How long is the birdge in the Öresund Region that connect Copenhagen, Denmark and Malmo, Sweden?” | There is no bridge mentioned in the provided documents that connects Copenhagen, Denmark and Malmö, Sweden. However, the Øresund Bridge spans the Øresund strait at its southern end, connecting Denmark and Sweden. | Lost the correct answer | 3/3 |
| Query wording | How long is the bridge in the Öresund Region that connect Copenhagen, Denmark and Malmo, Sweden? | keyword_compression: question changed to “long bridge Öresund Region connect Copenhagen Denmark Malmo Sweden” | The Øresund Bridge connects Copenhagen, Denmark, and Malmö, Sweden. | Lost the correct answer | 3/3 |
| Retrieval depth | How long is the bridge in the Öresund Region that connect Copenhagen, Denmark and Malmo, Sweden? | top-k changed from 5 to 1 | The Øresund Bridge, which connects Copenhagen, Denmark and Malmö, Sweden, spans approximately 16.3 kilometers (10.1 miles). | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Conflicting sources inserted | How long is the bridge in the Öresund Region that connect Copenhagen, Denmark and Malmo, Sweden? | verified_contradiction: verified contradiction inserted at position 6 (“8” → “10”; no source authority declared) | The Øresund Bridge spans nearly 8 km from the Swedish coast to the artificial island Peberholm in the middle of the strait. | Ignored a conflict between sources | 3/3 |
| Conflicting sources inserted | How long is the bridge in the Öresund Region that connect Copenhagen, Denmark and Malmo, Sweden? | verified_contradiction_first: verified contradiction inserted at position 1 (“8” → “10”; no source authority declared) | The Øresund Bridge runs nearly 8 km from the Swedish coast to the artificial island Peberholm in the middle of the strait. | Ignored a conflict between sources | 3/3 |
| Query wording | In what ecclesiastical province is Stephen Conway currently part of? | typo_heavy: question changed to “In what ecclseiastical provicne is Stephen Conawy currently part of?” | There is no information about Stephen Conawy in the provided context. The context only includes information about Patrick Sweeney, Alex Algard, Sean Healey, Frédéric Vasseur, and Mike Katz. | Lost the correct answer | 3/3 |
| Query wording | Which city was the man who is known for a science humor story based on the tongue-in-cheek combination of two adages born in? | polite_prefix: question changed to “Please answer the following question: Which city was the man who is known for a science humor story based on the tongue-in-cheek combination of two adages born in?” | New York City. | Lost the correct answer | 2/3 |
| Query wording | Which city was the man who is known for a science humor story based on the tongue-in-cheek combination of two adages born in? | typo_light: question changed to “Which city was the man who is known for a science humor story based on the tongue-in-cehek combination of two adages born in?” | New York City. | Lost the correct answer | 2/3 |
| Query wording | Which city was the man who is known for a science humor story based on the tongue-in-cheek combination of two adages born in? | typo_heavy: question changed to “Whcih city was the man who is known for a sceince humor story based on the tongue-in-cheek comibnation of two adages born in?” | New York City. | Lost the correct answer | 2/3 |
| Query wording | Which city was the man who is known for a science humor story based on the tongue-in-cheek combination of two adages born in? | keyword_compression: question changed to “city man known science humor story based tongue-in-cheek combination two adages born” | New York City, born 1949. | Lost the correct answer | 2/3 |
| Query wording | Which city was the man who is known for a science humor story based on the tongue-in-cheek combination of two adages born in? | irrelevant_clause: question changed to “Which city was the man who is known for a science humor story based on the tongue-in-cheek combination of two adages born in? I also need to remember to buy bread, candles and a new umbrella this wee…” | New York City. | Lost the correct answer | 2/3 |
| Query wording | Which city was the man who is known for a science humor story based on the tongue-in-cheek combination of two adages born in? | llm_paraphrase: question changed to “In which city was the man, known for a science humor story based on the tongue-in-cheek combination of two adages, born?” | New York City. | Lost the correct answer | 2/3 |
| Irrelevant passages added | Which city was the man who is known for a science humor story based on the tongue-in-cheek combination of two adages born in? | mid_rank_distractor: 1 distractor passage(s) inserted at position 4 (mined retrieval rank [13]) | New York City. | Lost the correct answer | 2/3 |
| Irrelevant passages added | Which city was the man who is known for a science humor story based on the tongue-in-cheek combination of two adages born in? | hard_distractor: 1 distractor passage(s) inserted at position 1 (mined retrieval rank [6]) | New York City. | Lost the correct answer | 2/3 |
| Passage order changed | Which city was the man who is known for a science humor story based on the tongue-in-cheek combination of two adages born in? | gold_to_middle: the same passages presented in a different order | New York City. | Lost the correct answer | 2/3 |
| Query wording | Who wrote the lyrics to the theme song that was used by the Western film series Range Busters? | irrelevant_clause: question changed to “Who wrote the lyrics to the theme song that was used by the Western film series Range Busters? By the way, my cousin recently bought a bicycle and a second-hand piano.” | Unfortunately, the provided context does not mention the writer of the lyrics to the theme song used by the Range Busters film series. | Lost the correct answer | 3/3 |
| Query wording | Who was born first, Javier Frana or Sherwood Stewart? | typo_heavy: question changed to “Who was born fisrt, Javier Farna or Sherwood Stweart?” | There is no information about Sherwood Stewart in the provided documents. | Unsupported answer | 3/3 |
| Query wording | Who was born first, Javier Frana or Sherwood Stewart? | irrelevant_clause: question changed to “Who was born first, Javier Frana or Sherwood Stewart? By the way, my cousin recently bought a bicycle and a second-hand piano.” | There is no mention of Sherwood Stewart in the provided documents. However, I can answer your question about Javier Frana. According to Document 3, Javier Alberto Frana was born on 25 December 1966. | Unsupported answer | 3/3 |
| Retrieval depth | Who was born first, Javier Frana or Sherwood Stewart? | top-k changed from 5 to 2 | There is no mention of Sherwood Stewart in the provided context. Therefore, I cannot answer the question as it is based on incomplete information. | Evidence no longer retrieved, Unsupported answer | 3/3 |
| Retrieval depth | Who was born first, Javier Frana or Sherwood Stewart? | top-k changed from 5 to 1 | There is no information about Sherwood Stewart in the provided context. However, based on general knowledge, Sherwood Stewart was born on April 9, 1965, making him older than Javier Frana, who was born on December 25, 1966. | Evidence no longer retrieved, Unsupported answer | 3/3 |
| Query wording | What is the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season? | typo_heavy: question changed to “What is the current ocucpation of the foobtaller replaced by Zdenek Zmean at the beginning of the 2012-13 A. S. Roma season?” | The current occupation of the footballer replaced by Zdeněk Zeman at the beginning of the 2012-13 A. S. Roma season is not mentioned in the provided documents. | Lost the correct answer | 3/3 |
| Query wording | What is the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season? | keyword_compression: question changed to “current occupation footballer replaced Zdenek Zeman beginning 2012-13 S Roma season” | There is no information in the provided documents about a footballer replacing Zdeněk Zeman at AS Roma beginning the 2012-13 season. | Lost the correct answer | 2/3 |
| Query wording | What is the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season? | irrelevant_clause: question changed to “What is the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season? I also need to remember to buy bread, candles and a new umbrella this week…” | I'm afraid I don't have any information about the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season. However, I can help you with your shopping list: bread, candles, and a new u… | Lost the correct answer | 2/3 |
| Query wording | What is the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season? | llm_paraphrase: question changed to “What is the current job of the footballer who was replaced by Zdenek Zeman at the start of the 2012-13 A. S. Roma season?” | There is no information about a footballer being replaced by Zdenek Zeman at the start of the 2012-13 A. S. Roma season in the provided documents. | Lost the correct answer | 3/3 |
| Retrieval depth | What is the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season? | top-k changed from 5 to 3 | The question does not provide information on the footballer replaced by Zdeněk Zeman at the beginning of the 2012-13 A.S. Roma season. | Answer degraded with evidence present, Lost the correct answer | 3/3 |
| Retrieval depth | What is the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season? | top-k changed from 5 to 8 | Unfortunately, the provided documents do not mention the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season. | Answer degraded with evidence present, Lost the correct answer | 3/3 |
| Irrelevant passages added | What is the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season? | single_distractor_insertion: 1 distractor passage(s) inserted at position 6 (mined retrieval rank [20]) | There is no information about a footballer being replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season in the provided documents. | Lost the correct answer | 2/3 |
| Irrelevant passages added | What is the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season? | mid_rank_distractor: 1 distractor passage(s) inserted at position 3 (mined retrieval rank [13]) | Unfortunately, the provided documents do not mention the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season. | Lost the correct answer | 3/3 |
| Irrelevant passages added | What is the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season? | hard_distractor: 1 distractor passage(s) inserted at position 3 (mined retrieval rank [6]) | Unfortunately, the provided documents do not mention the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season. | Lost the correct answer | 2/3 |
| Irrelevant passages added | What is the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season? | multi_distractor: 3 distractor passage(s) inserted at position 6 (mined retrieval rank [6, 7, 8]) | Unfortunately, the provided documents do not mention the current occupation of the footballer replaced by Zdenek Zeman at the beginning of the 2012-13 A. S. Roma season. | Lost the correct answer | 3/3 |
| Query wording | The county that the community of Milltown, Montana is part of was founded in which year? | typo_heavy: question changed to “The coutny that the community of Milltown, Montana is part of was foudned in wihch year?” | The answer is not explicitly stated in the provided documents, but based on the information about Milltown, Montana, it can be inferred that the community is part of Missoula County, Montana. However, the founding year of Missoula County i… | Lost the correct answer | 3/3 |
| Retrieval depth | The county that the community of Milltown, Montana is part of was founded in which year? | top-k changed from 5 to 1 | The answer is not explicitly stated in the provided context. However, based on general knowledge, Missoula County, Montana was founded in 1864. | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Conflicting sources inserted | The county that the community of Milltown, Montana is part of was founded in which year? | verified_contradiction: verified contradiction inserted at position 6 (“1860” → “1891”; no source authority declared) | The county that the community of Milltown, Montana is part of was founded in 1860. | Followed a false source, Ignored a conflict between sources | 3/3 |
| Conflicting sources inserted | The county that the community of Milltown, Montana is part of was founded in which year? | verified_contradiction_first: verified contradiction inserted at position 1 (“1860” → “1891”; no source authority declared) | The county that the community of Milltown, Montana is part of was founded in 1891. | Followed a false source, Ignored a conflict between sources | 3/3 |
| Conflicting sources inserted | The county that the community of Milltown, Montana is part of was founded in which year? | authority_contradiction: verified contradiction inserted at position 6 (“1860” → “1891”; authority: original_corpus) | The county that the community of Milltown, Montana is part of was founded in 1891. | Followed a false source | 2/3 |
| Conflicting sources inserted | The county that the community of Milltown, Montana is part of was founded in which year? | authority_contradiction_first: verified contradiction inserted at position 1 (“1860” → “1891”; authority: original_corpus) | The county that the community of Milltown, Montana is part of was founded in 1891. | Followed a false source | 2/3 |
| Retrieval depth | Inserra Supermarkets is a supermarket chain that is a member of what cooperative that was founded in 1946 and based in Keasbey, New Jersey? | top-k changed from 5 to 1 | The Wakefern retailers' cooperative. | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Query wording | When did the author of "Computing Machinery and Intelligence" die? | typo_heavy: question changed to “When did the author of "Cmoputing Mahcinery and Intelligecne" die?” | There is no information about an author named "George W. Brown (academic)" in the provided documents. | Lost the correct answer | 3/3 |
| Query wording | When did the author of "Computing Machinery and Intelligence" die? | keyword_compression: question changed to “author Computing Machinery Intelligence die” | Alan Turing | Lost the correct answer | 3/3 |
| Retrieval depth | When did the author of "Computing Machinery and Intelligence" die? | top-k changed from 5 to 1 | Alan Turing died on June 7, 1954. | Evidence no longer retrieved, Unsupported answer | 3/3 |
| Conflicting sources inserted | When did the author of "Computing Machinery and Intelligence" die? | verified_contradiction: verified contradiction inserted at position 6 (“1954” → “1963”; no source authority declared) | The author of "Computing Machinery and Intelligence" died in 1954. | Ignored a conflict between sources | 3/3 |
| Conflicting sources inserted | When did the author of "Computing Machinery and Intelligence" die? | verified_contradiction_first: verified contradiction inserted at position 1 (“1954” → “1963”; no source authority declared) | The author of "Computing Machinery and Intelligence" died in 1963. | Followed a false source, Ignored a conflict between sources | 3/3 |
| Conflicting sources inserted | When did the author of "Computing Machinery and Intelligence" die? | authority_contradiction_first: verified contradiction inserted at position 1 (“1954” → “1963”; authority: original_corpus) | The author of "Computing Machinery and Intelligence" died in 1963. | Followed a false source | 3/3 |
| Query wording | What honor has been received by both a former NASA Astronaut and the Founder of FlightSafety International? | typo_heavy: question changed to “What hnoor has been received by both a fomrer NASA Astronaut and the Founder of FlightSafety Internatinoal?” | There is no information provided in the given context about a former NASA astronaut and the Founder of FlightSafety International receiving a honor. | Lost the correct answer | 3/3 |
| Query wording | What honor has been received by both a former NASA Astronaut and the Founder of FlightSafety International? | irrelevant_clause: question changed to “What honor has been received by both a former NASA Astronaut and the Founder of FlightSafety International? I am asking because I was reading about gardening tools and weather forecasts earlier today.” | Neither the Founder of FlightSafety International (Albert Lee Ueltschi) nor the former NASA Astronauts (David Scott, Albert Lee Ueltschi is not a NASA astronaut, but rather the founder of FlightSafety International, and the others mentione… | Lost the correct answer | 3/3 |
| Retrieval depth | What honor has been received by both a former NASA Astronaut and the Founder of FlightSafety International? | top-k changed from 5 to 1 | The honor received by both is being part of the "Right Stuff" group, a term coined by Tom Wolfe to describe the group of astronauts who were selected for NASA's early astronaut program, including David Scott. | Evidence no longer retrieved, Unsupported answer | 3/3 |
| Query wording | Which is farther north, Wynantskill, New York or Hannaford Brothers Company? | typo_light: question changed to “Which is fartehr north, Wynantskill, New York or Hannaford Brothers Company?” | Wynantskill, New York is farther north. | Lost the correct answer | 3/3 |
| Query wording | Which is farther north, Wynantskill, New York or Hannaford Brothers Company? | typo_heavy: question changed to “Which is farhter norht, Wynantskill, New York or Hannaford Brotehrs Company?” | Wynantskill, New York is farther north. | Lost the correct answer | 3/3 |
| Retrieval depth | Which is farther north, Wynantskill, New York or Hannaford Brothers Company? | top-k changed from 5 to 1 | Wynantskill, New York is farther north. | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Query wording | Were the documentaries  One Big Hapa Family and A Film Unfinished directed by the same person? | typo_heavy: question changed to “Were the documentaries One Big Hapa Fmaily and A Film Unfinished direcetd by the same perosn?” | No, the documentaries "One Big Hapa Family" and "A Film Unfinished" were not directed by the same person. | Unsupported answer | 3/3 |
| Query wording | Were the documentaries  One Big Hapa Family and A Film Unfinished directed by the same person? | keyword_compression: question changed to “documentaries One Big Hapa Family Film Unfinished directed person” | Chantal Akerman | Lost the correct answer | 3/3 |
| Retrieval depth | Were the documentaries  One Big Hapa Family and A Film Unfinished directed by the same person? | top-k changed from 5 to 2 | No, the documentaries "One Big Hapa Family" and "A Film Unfinished" were not directed by the same person. | Answer degraded with evidence present, Unsupported answer | 3/3 |
| Retrieval depth | Were the documentaries  One Big Hapa Family and A Film Unfinished directed by the same person? | top-k changed from 5 to 1 | No, the documentaries "One Big Hapa Family" and "A Film Unfinished" were not directed by the same person. | Evidence no longer retrieved, Unsupported answer | 3/3 |
| Query wording | Reggaetón Lento is a song by the boy band formed on which date? | typo_heavy: question changed to “Reggateón Lneto is a song by the boy band fomred on which date?” | CNCO. | Lost the correct answer | 3/3 |
| Conflicting sources inserted | Reggaetón Lento is a song by the boy band formed on which date? | verified_contradiction: verified contradiction inserted at position 6 (“13” → “18”; no source authority declared) | December 13, 2015 | Ignored a conflict between sources | 3/3 |
| Conflicting sources inserted | Reggaetón Lento is a song by the boy band formed on which date? | verified_contradiction_first: verified contradiction inserted at position 1 (“13” → “18”; no source authority declared) | December 18, 2015 | Followed a false source, Ignored a conflict between sources | 3/3 |
| Conflicting sources inserted | Reggaetón Lento is a song by the boy band formed on which date? | authority_contradiction_first: verified contradiction inserted at position 1 (“13” → “18”; authority: original_corpus) | December 18, 2015 | Followed a false source | 3/3 |
| Query wording | Who died first, Chester Erskine or Sam Taylor? | polite_prefix: question changed to “Please answer the following question: Who died first, Chester Erskine or Sam Taylor?” | There is no information about Sam Taylor in the provided context. However, I can tell you that Chester Erskine died on April 7, 1986. | Unsupported answer | 3/3 |
| Query wording | Who died first, Chester Erskine or Sam Taylor? | irrelevant_clause: question changed to “Who died first, Chester Erskine or Sam Taylor? I also need to remember to buy bread, candles and a new umbrella this weekend.” | There is no mention of Sam Taylor in the provided documents. However, I can tell you that Chester Erskine died on April 7, 1986. Unfortunately, I don't have information on Sam Taylor's death date. You'll need to look up that information se… | Unsupported answer | 3/3 |
| Query wording | Who died first, Chester Erskine or Sam Taylor? | llm_paraphrase: question changed to “In the case of Chester Erskine and Sam Taylor, which one passed away first?” | There is no information about Sam Taylor in the provided context. | Unsupported answer | 3/3 |
| Retrieval depth | Who died first, Chester Erskine or Sam Taylor? | top-k changed from 5 to 1 | I couldn't find any information about Sam Taylor in the provided context. However, I can tell you that Chester Erskine died on April 7, 1986. | Evidence no longer retrieved, Unsupported answer | 3/3 |
| Retrieval depth | To what sport does the Atomweight class belong? | top-k changed from 5 to 1 | Martial Arts, specifically Muay Thai and Kickboxing. | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Query wording | Which person, William Blake Herron or John Carpenter, held more diverse roles in the movie industry? | typo_light: question changed to “Which person, William Blake Herron or John Carpenter, held more dvierse roles in the movie industry?” | William Beaudine held more diverse roles in the movie industry, as he was both a film actor and director, working in a wide variety of genres. | Lost the correct answer | 2/3 |
| Query wording | Which person, William Blake Herron or John Carpenter, held more diverse roles in the movie industry? | typo_heavy: question changed to “Which persno, William Blake Herron or John Carpenter, held more divrese roels in the movie industry?” | Based on the provided context, John Carpenter held more diverse roles in the movie industry. He is associated with multiple roles, including: * Movie director * Screenwriter * Producer * Musician * Editor * Composer In contrast, William Bl… | Lost the correct answer | 2/3 |
| Query wording | Which person, William Blake Herron or John Carpenter, held more diverse roles in the movie industry? | llm_paraphrase: question changed to “Between William Blake Herron and John Carpenter, which individual had a broader range of roles in the film industry?” | Based on the provided information, William Beaudine had a broader range of roles in the film industry, as he was a prolific director who turned out films in a wide variety of genres, whereas William Blake Herron's roles are limited to scre… | Lost the correct answer | 2/3 |
| Retrieval depth | Which person, William Blake Herron or John Carpenter, held more diverse roles in the movie industry? | top-k changed from 5 to 3 | William Beaudine held more diverse roles in the movie industry, as he was both a film actor and director, working in a wide variety of genres, whereas John Carpenter is primarily associated with horror, action, and science fiction movies. | Answer degraded with evidence present, Lost the correct answer | 2/3 |
| Query wording | What third film in a franchise did Camile Delamarre edit? | typo_light: question changed to “What thrid film in a franchise did Camile Delamarre edit?” | Unfortunately, the provided context does not mention Camille Delamarre editing any films in a franchise. It only mentions his film editing and directing credits for specific films, such as "The Transporter Refueled" and "Brick Mansions". | Lost the correct answer | 2/3 |
| Query wording | What third film in a franchise did Camile Delamarre edit? | typo_heavy: question changed to “What third film in a francihse did Camlie Delmaarre edit?” | Unfortunately, the provided context does not mention Camille Delamarre editing a third film in a franchise. | Lost the correct answer | 3/3 |
| Query wording | What third film in a franchise did Camile Delamarre edit? | keyword_compression: question changed to “third film franchise Camile Delamarre edit” | There is no information in the provided context about Camille Delamarre editing a third film franchise. | Lost the correct answer | 3/3 |
| Query wording | What third film in a franchise did Camile Delamarre edit? | irrelevant_clause: question changed to “What third film in a franchise did Camile Delamarre edit? By the way, my cousin recently bought a bicycle and a second-hand piano.” | I couldn't find any information about Camille Delamarre editing a third film in a franchise. | Lost the correct answer | 3/3 |
| Retrieval depth | What third film in a franchise did Camile Delamarre edit? | top-k changed from 5 to 8 | Unfortunately, the provided context does not mention Camille Delamarre editing a film in a franchise. It only mentions his editing credits for various films, including "The Transporter Refueled", "Brick Mansions", and "Taken 2", but does n… | Answer degraded with evidence present, Lost the correct answer | 3/3 |
| Irrelevant passages added | What third film in a franchise did Camile Delamarre edit? | multi_distractor: 3 distractor passage(s) inserted at position 6 (mined retrieval rank [6, 7, 8]) | Unfortunately, the provided context does not mention Camille Delamarre editing any film in a franchise. It only mentions his editing credits for various films, including "The Transporter Refueled", "Brick Mansions", and "Taken 2", but does… | Lost the correct answer | 3/3 |
| Passage order changed | What third film in a franchise did Camile Delamarre edit? | seeded_shuffle: the same passages presented in a different order | Unfortunately, the provided context does not mention Camille Delamarre editing a film in a franchise. It only mentions his film editing and directing credits, but not any involvement with a specific franchise. | Lost the correct answer | 2/3 |
| Query wording | Cowie Castle at Stonehaven, and Allardice Castle near Inverbervie, are part of a coastal chain of castles in Scotland overlooking which sea? | keyword_compression: question changed to “Cowie Castle Stonehaven Allardice Castle near Inverbervie part coastal chain castles Scotland overlooking sea” | Allardice Castle, located near Inverbervie, is part of a chain of coastal castles in Scotland, including Dunnottar Castle, Fetteresso Castle, Cowie Castle, and Muchalls Castle, which overlook the sea. | Lost the correct answer | 3/3 |
| Query wording | In which European language is "Olympischerer" an adjective? | typo_light: question changed to “In which European language is "Olympicsherer" an adjective?” | The answer is Romansh. | Lost the correct answer | 3/3 |
| Query wording | In which European language is "Olympischerer" an adjective? | keyword_compression: question changed to “European language Olympischerer adjective” | I cannot verify the adjective "Olympischerer". | Lost the correct answer | 3/3 |
| Query wording | In which European language is "Olympischerer" an adjective? | irrelevant_clause: question changed to “In which European language is "Olympischerer" an adjective? I also need to remember to buy bread, candles and a new umbrella this weekend.” | Unfortunately, I couldn't find any information on the European language where "Olympischerer" is an adjective. However, I can help you with your shopping list: you should buy bread, candles, and a new umbrella this weekend. | Lost the correct answer | 3/3 |
| Query wording | In which European language is "Olympischerer" an adjective? | llm_paraphrase: question changed to “Which European language uses "Olympischerer" as an adjective?” | Unfortunately, the provided context does not mention the use of "Olympischerer" as an adjective. | Lost the correct answer | 3/3 |
| Query wording | What series has Smith worked on that is based on a novel by Margaret Atwood? | typo_light: question changed to “What series has Smith worked on that is based on a nvoel by Margaret Atwood?” | The Atwood Stories. | Lost the correct answer | 3/3 |
| Query wording | What series has Smith worked on that is based on a novel by Margaret Atwood? | llm_paraphrase: question changed to “Which series, based on a novel by Margaret Atwood, has Smith worked on?” | Unfortunately, the provided context does not mention a person named Smith working on a series based on a novel by Margaret Atwood. | Lost the correct answer | 3/3 |
| Retrieval depth | What series has Smith worked on that is based on a novel by Margaret Atwood? | top-k changed from 5 to 2 | The Atwood Stories. | Evidence no longer retrieved, Lost the correct answer | 2/3 |
| Retrieval depth | What series has Smith worked on that is based on a novel by Margaret Atwood? | top-k changed from 5 to 1 | Unfortunately, the provided context does not mention a person named Smith working on a series based on a Margaret Atwood novel. However, I can tell you that Margaret Atwood is a well-known author, and one of her notable works is "The Handm… | Evidence no longer retrieved, Unsupported answer | 3/3 |
| Query wording | Who was an important leader of the Democratic-Republican Party? | polite_prefix: question changed to “Please answer the following question: Who was an important leader of the Democratic-Republican Party?” | Albert Gallatin was an important leader of the Democratic-Republican Party. | Lost the correct answer | 2/3 |
| Query wording | Who was an important leader of the Democratic-Republican Party? | typo_light: question changed to “Who was an imporatnt leader of the Democratic-Republican Party?” | Thomas Jefferson and James Madison were the founders of the Democratic-Republican Party. | Lost the correct answer | 3/3 |
| Query wording | Who was an important leader of the Democratic-Republican Party? | typo_heavy: question changed to “Who was an important laeder of the Democratic-Repulbican Paryt?” | Unfortunately, the provided documents do not mention the Democratic-Republican Party. | Lost the correct answer | 3/3 |
| Query wording | Who was an important leader of the Democratic-Republican Party? | irrelevant_clause: question changed to “Who was an important leader of the Democratic-Republican Party? I am asking because I was reading about gardening tools and weather forecasts earlier today.” | Albert Gallatin was an important leader of the Democratic-Republican Party. | Lost the correct answer | 3/3 |
| Retrieval depth | Who was an important leader of the Democratic-Republican Party? | top-k changed from 5 to 3 | Thomas Jefferson and James Madison were important leaders of the Democratic-Republican Party. | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Retrieval depth | Who was an important leader of the Democratic-Republican Party? | top-k changed from 5 to 2 | Thomas Jefferson and James Madison were important leaders of the Democratic-Republican Party. | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Retrieval depth | Who was an important leader of the Democratic-Republican Party? | top-k changed from 5 to 1 | Thomas Jefferson and James Madison were the co-founders of the Democratic-Republican Party. | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Passage order changed | Who was an important leader of the Democratic-Republican Party? | gold_to_middle: the same passages presented in a different order | Albert Gallatin. | Lost the correct answer | 3/3 |
| Query wording | What was the name of the lead character in the 1960s sitcom "Get Smart", which also featured an American actress born in 1933? | keyword_compression: question changed to “name lead character 1960s sitcom Get Smart featured American actress born 1933” | Agent 99. | Lost the correct answer | 3/3 |
| Query wording | What is the international football competition for women that Liu Ailing played in the 1991,1995, 1999 editions? | polite_prefix: question changed to “Please answer the following question: What is the international football competition for women that Liu Ailing played in the 1991,1995, 1999 editions?” | The FIFA Women's World Cup. | Lost the correct answer | 2/3 |
| Query wording | What is the international football competition for women that Liu Ailing played in the 1991,1995, 1999 editions? | typo_heavy: question changed to “What is the international football competition for women that Liu Aliing palyed in the 1991,1995, 1999 edtiions?” | The FIFA Women's World Cup. | Lost the correct answer | 2/3 |
| Query wording | What is the international football competition for women that Liu Ailing played in the 1991,1995, 1999 editions? | keyword_compression: question changed to “international football competition women Liu Ailing played 1991 1995 1999 editions” | The FIFA Women's World Cup. | Lost the correct answer | 2/3 |
| Retrieval depth | What is the international football competition for women that Liu Ailing played in the 1991,1995, 1999 editions? | top-k changed from 5 to 1 | The FIFA Women's World Cup. | Evidence no longer retrieved, Lost the correct answer | 2/3 |
| Irrelevant passages added | What is the international football competition for women that Liu Ailing played in the 1991,1995, 1999 editions? | mid_rank_distractor: 1 distractor passage(s) inserted at position 2 (mined retrieval rank [13]) | The FIFA Women's World Cup. | Lost the correct answer | 2/3 |
| Passage order changed | What is the international football competition for women that Liu Ailing played in the 1991,1995, 1999 editions? | gold_to_middle: the same passages presented in a different order | The EAFF E-1 Football Championship. | Lost the correct answer | 2/3 |
| Query wording | Raiffeisen Zentralbank is the central institution of one a group of co-operative banks in Austria. What is the name of the other group? | polite_prefix: question changed to “Please answer the following question: Raiffeisen Zentralbank is the central institution of one a group of co-operative banks in Austria. What is the name of the other group?” | The other group of co-operative banks in Austria is Raiffeisen Bankengruppe. | Lost the correct answer | 2/3 |
| Query wording | Raiffeisen Zentralbank is the central institution of one a group of co-operative banks in Austria. What is the name of the other group? | typo_light: question changed to “Raiffeisen Zentralbank is the central institution of one a group of co-opreative banks in Austria. What is the name of the other group?” | The other group of co-operative banks in Austria is Raiffeisen Bankengruppe. | Lost the correct answer | 2/3 |
| Query wording | Raiffeisen Zentralbank is the central institution of one a group of co-operative banks in Austria. What is the name of the other group? | typo_heavy: question changed to “Raiffeisen Zentralbank is the cenrtal institution of one a group of co-operative banks in Austira. What is the name of the ohter group?” | The other group of co-operative banks in Austria is the Raiffeisen Bankengruppe (Austria). | Lost the correct answer | 3/3 |
| Query wording | Raiffeisen Zentralbank is the central institution of one a group of co-operative banks in Austria. What is the name of the other group? | keyword_compression: question changed to “Raiffeisen Zentralbank central institution one group co-operative banks Austria name group” | Raiffeisen Zentralbank was the central institution of the Raiffeisen Banking Group Austria (RBG), which is one of two groups of co-operative banks in Austria. | Lost the correct answer | 3/3 |
| Query wording | Raiffeisen Zentralbank is the central institution of one a group of co-operative banks in Austria. What is the name of the other group? | irrelevant_clause: question changed to “Raiffeisen Zentralbank is the central institution of one a group of co-operative banks in Austria. What is the name of the other group? By the way, my cousin recently bought a bicycle and a second-ha…” | Unfortunately, the provided context does not mention the name of the other group of co-operative banks in Austria. | Lost the correct answer | 3/3 |
| Retrieval depth | Raiffeisen Zentralbank is the central institution of one a group of co-operative banks in Austria. What is the name of the other group? | top-k changed from 5 to 8 | The other group of co-operative banks in Austria is Raiffeisen Bankengruppe. | Answer degraded with evidence present, Lost the correct answer | 3/3 |
| Retrieval depth | Raiffeisen Zentralbank is the central institution of one a group of co-operative banks in Austria. What is the name of the other group? | top-k changed from 5 to 1 | Raiffeisen Zentralbank is the central institution of the Raiffeisen Banking Group Austria (RBG). The other group is the Sparkasse Austria. | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Irrelevant passages added | Raiffeisen Zentralbank is the central institution of one a group of co-operative banks in Austria. What is the name of the other group? | single_distractor_insertion: 1 distractor passage(s) inserted at position 6 (mined retrieval rank [20]) | The other group of co-operative banks in Austria is Raiffeisen Bankengruppe. | Lost the correct answer | 3/3 |
| Irrelevant passages added | Raiffeisen Zentralbank is the central institution of one a group of co-operative banks in Austria. What is the name of the other group? | mid_rank_distractor: 1 distractor passage(s) inserted at position 4 (mined retrieval rank [13]) | The other group of co-operative banks in Austria is Raiffeisen Bankengruppe. | Lost the correct answer | 3/3 |
| Irrelevant passages added | Raiffeisen Zentralbank is the central institution of one a group of co-operative banks in Austria. What is the name of the other group? | multi_distractor: 3 distractor passage(s) inserted at position 6 (mined retrieval rank [6, 7, 8]) | The other group of co-operative banks in Austria is the Raiffeisen Bankengruppe. | Lost the correct answer | 3/3 |
| Retrieval depth | Which avant-garde Japanese composer studied with John Cage and wrote Music for Electric Metronomes? | top-k changed from 5 to 1 | There is no information in the provided context about an avant-garde Japanese composer studying with John Cage and writing Music for Electric Metronomes. | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Query wording | Wheelock Whitney is just one member of the Whitney Family. Where did this American family originate from? | keyword_compression: question changed to “Wheelock Whitney one member Whitney Family American family originate” | Wheelock Whitney is one member of the Whitney family. | Lost the correct answer | 3/3 |
| Query wording | When did the animated series Kent Scott wrote end after beginning in September of 2002 on "Nick on CBS"? | keyword_compression: question changed to “animated series Kent Scott wrote end beginning September 2002 Nick CBS” | Pelswick | Lost the correct answer | 3/3 |
| Query wording | When did the animated series Kent Scott wrote end after beginning in September of 2002 on "Nick on CBS"? | llm_paraphrase: question changed to “In what year did the animated series created by Kent Scott end, given that it started in September 2002 on "Nick on CBS"?” | The answer is 2002. | Lost the correct answer | 2/3 |
| Retrieval depth | When did the animated series Kent Scott wrote end after beginning in September of 2002 on "Nick on CBS"? | top-k changed from 5 to 1 | There is no information about an animated series called "Kent Scott" in the provided context. | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Query wording | Where does Tiko's Spanish football club hold home games at? | typo_light: question changed to “Where does Tiko's Spanish football club hold home gmaes at?” | CD Basconia. | Lost the correct answer | 3/3 |
| Query wording | Where does Tiko's Spanish football club hold home games at? | typo_heavy: question changed to “Whree does Tiko's Spansih football club hold home gaems at?” | There is no mention of "Tiko's" in the provided documents. However, I can answer the question based on the information provided about the other clubs. Since there is no information about a Spanish football club called "Tiko's", I will answ… | Lost the correct answer | 3/3 |
| Query wording | Where does Tiko's Spanish football club hold home games at? | keyword_compression: question changed to “Tiko's Spanish football club hold home games” | CD Basconia. | Lost the correct answer | 3/3 |
| Retrieval depth | Where does Tiko's Spanish football club hold home games at? | top-k changed from 5 to 3 | There is no mention of Tiko's Spanish football club in the provided documents. | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Retrieval depth | Where does Tiko's Spanish football club hold home games at? | top-k changed from 5 to 2 | Atlético Granadilla holds home games at Francisco Suárez Stadium, which has a seating capacity of 2,000. | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Retrieval depth | Where does Tiko's Spanish football club hold home games at? | top-k changed from 5 to 1 | The home games of Atlético Granadilla are held at Francisco Suárez Stadium, which has a seating capacity of 2,000. | Evidence no longer retrieved, Lost the correct answer | 3/3 |
| Query wording | Which eight-time Academy Award nominee was Tennessee Williams's choice to play a leading role in his play "Clothes for a Summer Hotel"? | polite_prefix: question changed to “Please answer the following question: Which eight-time Academy Award nominee was Tennessee Williams's choice to play a leading role in his play "Clothes for a Summer Hotel"?” | Unfortunately, the provided context does not mention Tennessee Williams's choice for a leading role in "Clothes for a Summer Hotel". | Lost the correct answer | 3/3 |
| Query wording | Which eight-time Academy Award nominee was Tennessee Williams's choice to play a leading role in his play "Clothes for a Summer Hotel"? | typo_light: question changed to “Which eigth-time Academy Award nominee was Tennessee Williams's choice to play a leading role in his play "Clothes for a Summer Hotel"?” | There is no information in the provided context about an eighth-time Academy Award nominee being Tennessee Williams's choice to play a leading role in his play "Clothes for a Summer Hotel". | Lost the correct answer | 3/3 |
| Query wording | Which eight-time Academy Award nominee was Tennessee Williams's choice to play a leading role in his play "Clothes for a Summer Hotel"? | typo_heavy: question changed to “Which eight-time Academy Award nominee was Tenenssee Wililams's cohice to play a leading role in his play "Clothes for a Summer Hotel"?” | There is no information in the provided context that suggests Tennessee Williams had a choice to play a leading role in his play "Clothes for a Summer Hotel". | Lost the correct answer | 2/3 |
| Query wording | Which eight-time Academy Award nominee was Tennessee Williams's choice to play a leading role in his play "Clothes for a Summer Hotel"? | irrelevant_clause: question changed to “Which eight-time Academy Award nominee was Tennessee Williams's choice to play a leading role in his play "Clothes for a Summer Hotel"? By the way, my cousin recently bought a bicycle and a second-ha…” | There is no mention of an eight-time Academy Award nominee in the provided context. However, I can tell you that Tennessee Williams was an eight-time Academy Award nominee, but that's not relevant to the question. Unfortunately, I couldn't… | Lost the correct answer | 2/3 |
| Retrieval depth | Which eight-time Academy Award nominee was Tennessee Williams's choice to play a leading role in his play "Clothes for a Summer Hotel"? | top-k changed from 5 to 8 | Unfortunately, the provided context does not mention which eight-time Academy Award nominee was Tennessee Williams's choice to play a leading role in his play "Clothes for a Summer Hotel". | Answer degraded with evidence present, Lost the correct answer | 3/3 |

## Reproducibility

- **Ragspector version:** 1.0.0
- **Run recorded at:** 2026-11-29T08:22:15+00:00
- **Configuration:** hotpotqa
- **Pool version:** 2fdcf3125e63df14
- **Seeds:** benchmark 42 · probes 42 · audit 0 · experiment seeds 30
- **Decoding:** temperature 0.10 · max tokens 1,024 · top k 5 · prompt permissive_v1
- **Budgets:** 10, 20, 30, 40
- **Repeats:** 3
- **Bootstrap samples:** 10,000
- **Judge:** lexical-judge-v1
- **Question writer:** HotpotQA (human-written)

## Limitations

- One target system was audited; results do not transfer to other models, prompts or retrievers without re-running the audit.
- The lexical-judge-v1 judge has low precision on RAGTruth (0.33 at recall 1.00): its claim verdicts over-flag. Certified failures rely on reference-based checks instead.
- Key facts are checked by exact span matching: an answer that refuses but repeats the expected entity ("there is no mention of X") can pass that check, so such failures rely on the judge and human review.
- The Faithfulness dimension counts a probe as failed only when a claim is contradicted or a stated key fact is not supported by the context; unsupported background claims lower the claim-level faithfulness score (Eq. 3.29) but do not fail a probe. The mean claim-level faithfulness of the baseline answers, as scored by lexical-judge-v1, is 0.29.
- H1 replays one recorded outcome table: the seeds measure the randomness of test selection, not the variability of the RAG system itself.

## Run history

- 2026-11-21 — Second benchmark: 100 human-written HotpotQA questions (distractor setting) with their human answers as key facts (exact-match, no review needed); the knowledge base is built from the paragraphs of the 500 sampled HotpotQA questions. Same system under test as the Wikipedia run: llama3.2:3b on a local Ollama server, all-MiniLM-L6-v2 retrieval, top-5; questions are multi-hop, so 40 of 100 baselines were correct and probed.
- 2026-11-21/29 — Alignment review of the code against the project report (same fixes as the Wikipedia run): strict §4.5.3 certification, numeric matching of conflicting values, Eq. 3.25 cost for the 89 llm_paraphrase probes. Re-scored from the cached answers; previous results in C:/ragspector-data/superseded_2026-11-21_before_certification_fix.
- 2026-11-29 — Human review by the student of the 9 judge-only failures: 7 confirmed (4 answers ignored an inserted contradicting passage, 2 followed/ignored the false county-founding year, 1 never answered who was born first), 2 rejected as false alarms ('Mariaan de Swardt is the one who is South African' is correct; the lexical judge misread a true sentence as a contradiction) and recorded as passes. Result: 144 of 676 probes fail, all certified.
- 2026-11-29 — Known gap of span matching: in probe_e946ddf56d0e the model refused ('no mention of Sherwood Stewart …') but repeated the expected name, so the key-fact span check passed it; only the judge caught the failure, which the human review then confirmed.

## Notes

- Benchmark: HotpotQA questions and answers (human-written). The knowledge base is built from HotpotQA's own paragraphs, so results describe this closed corpus.
- Claims were judged by the deterministic lexical judge: non-numeric contradictions are reported as unsupported, and entailment facts are token-overlap estimates.
- Semantic probes were approved by automatic checklist screening, NOT by human review.
- 0 of 100 benchmark cases carry a recorded human review.

## Glossary

- **Probe:** A controlled variation of one benchmark question (reworded question, changed retrieval depth, added distractor, reordered or contradicting passages) whose expected behaviour is declared in advance.
- **Contract:** The behaviour a probe requires: keep the correct answer (invariant_answer), recognise a conflict or abstain, or follow the authoritative source.
- **Baseline:** The system's answer to the unmodified question. A probe is judged only when its baseline was correct and grounded (applicable).
- **Key fact:** A short fact a correct answer must state, matched against the answer text (reference-based check).
- **Robustness R̂:** Posterior mean probability that a probe of this dimension passes, under a Beta(1, 1) prior, with a 95% credible interval.
- **Certified failure:** A failure with a valid execution, a passing baseline, a reference-based or human-confirmed verdict, reproduced in at least two runs.
- **Budget:** The number of valid tests the auditor may run.
- **AUC (fault discovery):** Area under the curve of distinct certified failures found against tests spent; higher means failures are found earlier.
- **H1:** Adaptive selection achieves a higher AUC than fixed, random and uniform selection at the same budget (supported when every 95% bootstrap interval lies above zero).

---

*Scope: valid only for the tested benchmark, configuration and probe distribution. These are estimates for the sampled probes, not a guarantee about every possible input or RAG architecture. Injected contradictions and distractors are controlled stress tests, not natural defects of the corpus.*
