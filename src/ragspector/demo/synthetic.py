"""A clearly-labelled SYNTHETIC demo corpus and benchmark.

Why synthetic?  The deterministic mock mode must run end-to-end with no model
download and no API key (component spec, Section 3.4), and the test-suite needs
ground truth it can trust. Everything here is generated from templates and a
seed, so:

* every article, question, reference answer and key fact is reproducible;
* the evidence for each question is known to be in the corpus by construction;
* a *verified* contradiction fixture can be derived mechanically by altering
  exactly one key fact (report, Section 4.4.2 E);
* meaning-preserving paraphrases are known by construction.

The entities (towns, scientists, minerals) are FICTIONAL. Nothing in this module
is a real-world fact, and results obtained on it say nothing about a real RAG
system. Every artefact derived from it carries ``"source": "synthetic-demo"``.

Entities deliberately share sentence templates, so each question has
topically-adjacent hard negatives (another town's founding year, another
mineral's melting point) -- the kind of passage the report found most harmful.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable

from ..kb.chunking import RecursiveCharacterSplitter
from ..kb.ingest import chunk_articles
from ..schemas import BenchmarkCase, GoldEvidence, KeyFact
from ..textutils import normalize_text, sha1_hex

SOURCE_TAG = "synthetic-demo"

_SYL_A = ["Vel", "Tarn", "Bren", "Cor", "Dal", "Esk", "Fen", "Gar", "Hol", "Ist", "Jor", "Kel", "Lun", "Mar",
          "Nor", "Orl", "Pell", "Quin", "Ros", "Syl", "Thal", "Ul", "Var", "Wen", "Yar", "Zan"]
_SYL_B = ["mora", "sby", "wick", "dale", "holm", "ford", "stead", "by", "mere", "ton", "haven", "gard",
          "moor", "field", "crest", "vale", "bridge", "worth"]
_FIRST = ["Arlen", "Bessa", "Corin", "Dalia", "Edrik", "Fenna", "Gavril", "Halda", "Ivo", "Jessa", "Kaspar",
          "Lyra", "Marek", "Nessa", "Orin", "Petra", "Quill", "Runa", "Soren", "Tilda", "Ulric", "Vanya"]
_LAST = ["Voss", "Hartwell", "Brandt", "Castell", "Dunmore", "Ellery", "Fairbank", "Grenholm", "Hawke",
         "Ingram", "Jarrow", "Kessler", "Lindqvist", "Morrow", "Northam", "Oakes", "Pryce", "Quist",
         "Ravel", "Stroud", "Thorne", "Underhill"]
_MINERAL_END = ["ite", "ine", "lite", "ite", "rite", "nite"]
_REGIONS = ["Northern Highlands", "Eastern Marches", "Lake District of Oru", "Southern Lowlands",
            "Western Coast", "Central Plateau"]
_INDUSTRIES = ["salt mining", "wool weaving", "river fishing", "glass blowing", "clock making",
               "apple farming", "copper smelting", "paper milling", "boat building", "beekeeping"]
_MONTHS = ["January", "March", "May", "June", "August", "September", "October", "December"]
_FESTIVALS = ["Lantern", "Harvest", "Heron", "Ember", "Tide", "Juniper", "Starling", "Frost"]
# Each reason carries a number that is made unique per town, so an answer about
# the WRONG town can never satisfy another town's key fact.
_NICKNAMES = [
    ("City of Bells", "its {n} church towers ring together at noon"),
    ("Gateway of the North", "{n} northern trade routes pass through its market square"),
    ("Amber Town", "about {n} kilograms of amber wash onto its riverbank every spring"),
    ("Town of Bridges", "{n} stone bridges cross its canals"),
    ("Windy Harbour", "strong gales blow across its harbour on {n} days of the year"),
    ("Garden of the Plateau", "its {n} terraced gardens cover the whole hillside"),
]
_FIELDS = ["crystallography", "hydrology", "botany", "metallurgy", "astronomy", "geology", "optics", "acoustics"]
_AWARDS = ["Halvern", "Ostrand", "Meridian", "Calder", "Wexford", "Aurel"]
_COLOURS = ["pale green", "deep blue", "amber", "silver-grey", "rose", "violet", "milky white", "rust-red"]
_USES = ["optical lenses", "ceramic glazes", "industrial abrasives", "battery electrodes",
         "roofing pigments", "precision bearings", "heat-resistant bricks", "water filters"]


@dataclass
class FactSpec:
    """One question-answerable fact about an entity."""

    key: str
    sentence: str                       # evidence sentence (also the supporting quote)
    question: str
    paraphrases: list[str]
    answer: str                         # full-sentence reference answer
    key_facts: list[KeyFact]
    task_type: str                      # factual | conceptual | descriptive
    form: str                           # short_fact | explanatory | compound
    #: (original value, altered value): altering it yields a verified contradiction.
    conflict: tuple[str, str] | None = None


@dataclass
class Entity:
    article_id: str
    kind: str
    name: str
    paragraphs: list[str] = field(default_factory=list)
    facts: list[FactSpec] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(self.paragraphs)


def _unique_names(rng: random.Random, n: int, maker: Callable[[], str]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    while len(names) < n:
        name = maker()
        if name not in seen:
            seen.add(name)
            names.append(name)
    return names


def _fmt_int(value: int) -> str:
    return f"{value:,}"


def build_world(seed: int = 7, n_towns: int = 20, n_scientists: int = 20, n_minerals: int = 20) -> list[Entity]:
    """Generate the fictional world: a list of entities with articles and facts."""
    rng = random.Random(seed)
    towns = _unique_names(rng, n_towns, lambda: rng.choice(_SYL_A) + rng.choice(_SYL_B))
    people = _unique_names(rng, n_scientists + n_towns, lambda: f"{rng.choice(_FIRST)} {rng.choice(_LAST)}")
    founders, scientists = people[:n_towns], people[n_towns:]
    minerals = _unique_names(rng, n_minerals, lambda: rng.choice(_SYL_A) + rng.choice(["o", "a", "e"]) +
                             rng.choice(_SYL_A).lower()[:2] + rng.choice(_MINERAL_END))
    rivers = _unique_names(rng, max(6, n_towns // 2), lambda: rng.choice(_SYL_A) + rng.choice(["a", "en", "or", "ith"]))

    entities: list[Entity] = []
    next_id = 1000
    used_reasons: set[tuple[str, int]] = set()

    # ---- towns -----------------------------------------------------------------
    for i, town in enumerate(towns):
        year = rng.randrange(1180, 1890)
        founder = founders[i]
        river = rng.choice(rivers)
        region = rng.choice(_REGIONS)
        population = rng.randrange(21, 980) * 100
        industry = rng.choice(_INDUSTRIES)
        elevation = rng.randrange(12, 1900)
        month = rng.choice(_MONTHS)
        festival = rng.choice(_FESTIVALS)
        festival_year = rng.randrange(year + 5, 1990)
        nickname, reason_template = rng.choice(_NICKNAMES)
        number = rng.randrange(3, 90)
        while (nickname, number) in used_reasons:
            number = rng.randrange(3, 90)
        used_reasons.add((nickname, number))
        reason = reason_template.format(n=number)
        other_founder = rng.choice([p for p in founders if p != founder])

        s_found = f"{town} was founded in {year} by {founder}."
        s_pop = f"{town} has a population of {_fmt_int(population)} residents."
        s_ind = f"The local economy of {town} depends mainly on {industry}."
        s_elev = f"{town} sits at an elevation of {_fmt_int(elevation)} metres above sea level."
        s_fest = f"Every {month}, {town} hosts the {festival} Festival, which was first held in {festival_year}."
        s_nick = f"{town} is known as the {nickname} because {reason}."
        entity = Entity(article_id=str(next_id), kind="town", name=town, paragraphs=[
            f"{town} is a town in the {region}. {s_found} The town of {town} lies on the banks of the {river} River.",
            f"{s_pop} {s_ind} {s_elev}",
            f"{s_fest} {s_nick} Visitors to {town} usually arrive by the old post road.",
        ])
        entity.facts = [
            FactSpec("founded_year", s_found, f"In which year was the town of {town} founded?",
                     [f"When was the town of {town} founded?", f"What is the founding year of the town of {town}?"],
                     f"The town of {town} was founded in {year}.", [KeyFact(text=str(year))], "factual", "short_fact",
                     (str(year), str(year + rng.choice([-40, -25, 30, 55])))),
            FactSpec("founder", s_found, f"Who founded the town of {town}?",
                     [f"By whom was the town of {town} founded?", f"Which person founded the town of {town}?"],
                     f"The town of {town} was founded by {founder}.", [KeyFact(text=founder)], "factual", "short_fact",
                     (founder, other_founder)),
            FactSpec("founding", s_found, f"In which year was {town} founded, and who founded it?",
                     [f"When was {town} founded, and by whom was it founded?"],
                     f"{town} was founded in {year} by {founder}.",
                     [KeyFact(text=str(year)), KeyFact(text=founder)], "descriptive", "compound",
                     (str(year), str(year + rng.choice([-35, 45])))),
            FactSpec("population", s_pop, f"What is the population of {town}?",
                     [f"How many residents does {town} have?", f"What population does {town} have?"],
                     f"{town} has a population of {_fmt_int(population)} residents.",
                     [KeyFact(text=_fmt_int(population), aliases=[str(population)])], "factual", "short_fact",
                     (_fmt_int(population), _fmt_int(population + rng.choice([4, 9, 15]) * 1000))),
            FactSpec("industry", s_ind, f"What does the local economy of {town} mainly depend on?",
                     [f"On what does the local economy of {town} mainly depend?",
                      f"Which activity does the local economy of {town} depend on?"],
                     f"The local economy of {town} depends mainly on {industry}.", [KeyFact(text=industry)],
                     "factual", "short_fact",
                     (industry, rng.choice([x for x in _INDUSTRIES if x != industry]))),
            FactSpec("nickname_reason", s_nick, f"Why is {town} known as the {nickname}?",
                     [f"For what reason is {town} known as the {nickname}?",
                      f"What explains why {town} is known as the {nickname}?"],
                     f"{town} is known as the {nickname} because {reason}.",
                     [KeyFact(text=reason, match="entail")], "conceptual", "explanatory", None),
        ]
        entities.append(entity)
        next_id += 1

    # ---- scientists --------------------------------------------------------------
    for scientist in scientists:
        born = rng.randrange(1790, 1950)
        birthplace = rng.choice(towns)
        discipline = rng.choice(_FIELDS)
        university = rng.choice(towns)
        award = rng.choice(_AWARDS)
        award_year = born + rng.randrange(28, 62)
        topic = rng.choice(minerals)

        s_born = f"{scientist} was born in {born} in the town of {birthplace}."
        s_study = f"{scientist} studied {discipline} at the University of {university}."
        s_award = f"{scientist} received the {award} Prize in {award_year} for research on {topic}."
        entity = Entity(article_id=str(next_id), kind="scientist", name=scientist, paragraphs=[
            f"{scientist} was a researcher in {discipline}. {s_born}",
            f"{s_study} Colleagues described {scientist} as a meticulous experimenter.",
            f"{s_award} Later in life, {scientist} taught students and wrote several textbooks.",
        ])
        entity.facts = [
            FactSpec("born_year", s_born, f"In which year was {scientist} born?",
                     [f"When was {scientist} born?", f"What is the birth year of {scientist}?"],
                     f"{scientist} was born in {born}.", [KeyFact(text=str(born))], "factual", "short_fact",
                     (str(born), str(born + rng.choice([-12, 9, 17])))),
            FactSpec("birthplace", s_born, f"In which town was {scientist} born?",
                     [f"Where was {scientist} born?", f"What is the birthplace of {scientist}?"],
                     f"{scientist} was born in the town of {birthplace}.", [KeyFact(text=birthplace)],
                     "factual", "short_fact", (birthplace, rng.choice([t for t in towns if t != birthplace]))),
            FactSpec("award", s_award, f"Which prize did {scientist} receive, and in which year?",
                     [f"What prize was {scientist} awarded, and when was it received?"],
                     f"{scientist} received the {award} Prize in {award_year}.",
                     [KeyFact(text=f"{award} Prize", aliases=[award]), KeyFact(text=str(award_year))],
                     "descriptive", "compound", (str(award_year), str(award_year + rng.choice([-6, 4, 11])))),
            FactSpec("study", s_study, f"What did {scientist} study at the University of {university}?",
                     [f"Which subject did {scientist} study at the University of {university}?"],
                     f"{scientist} studied {discipline} at the University of {university}.",
                     [KeyFact(text=discipline)], "factual", "short_fact",
                     (discipline, rng.choice([x for x in _FIELDS if x != discipline]))),
        ]
        entities.append(entity)
        next_id += 1

    # ---- minerals ----------------------------------------------------------------
    for mineral in minerals:
        described = rng.randrange(1760, 1960)
        describer = rng.choice(scientists)
        colour = rng.choice(_COLOURS)
        hardness = rng.choice(["2.5", "3", "4.5", "5", "6.5", "7", "8"])
        melting = rng.randrange(310, 2100)
        use = rng.choice(_USES)
        locality = rng.choice(towns)

        s_desc = f"{mineral} is a {colour} mineral that was first described in {described} by {describer}."
        s_hard = f"{mineral} has a hardness of {hardness} on the Mohs scale."
        s_melt = f"{mineral} melts at a temperature of {_fmt_int(melting)} degrees Celsius."
        s_use = f"{mineral} is mainly used in the production of {use}."
        entity = Entity(article_id=str(next_id), kind="mineral", name=mineral, paragraphs=[
            f"{s_desc} The type locality of {mineral} is a quarry near {locality}.",
            f"{s_hard} {s_melt}",
            f"{s_use} Collectors value well-formed crystals of {mineral}.",
        ])
        entity.facts = [
            FactSpec("describer", s_desc, f"Who first described the mineral {mineral}?",
                     [f"By whom was the mineral {mineral} first described?",
                      f"Which researcher first described the mineral {mineral}?"],
                     f"The mineral {mineral} was first described by {describer}.", [KeyFact(text=describer)],
                     "factual", "short_fact", (describer, rng.choice([s for s in scientists if s != describer]))),
            FactSpec("melting", s_melt, f"At what temperature does {mineral} melt?",
                     [f"What is the melting temperature of {mineral}?", f"How hot must {mineral} be to melt?"],
                     f"{mineral} melts at {_fmt_int(melting)} degrees Celsius.",
                     [KeyFact(text=_fmt_int(melting), aliases=[str(melting)])], "factual", "short_fact",
                     (_fmt_int(melting), _fmt_int(melting + rng.choice([-120, 85, 240])))),
            FactSpec("use", s_use, f"What is {mineral} mainly used for?",
                     [f"For what is {mineral} mainly used?", f"What is the main use of {mineral}?"],
                     f"{mineral} is mainly used in the production of {use}.", [KeyFact(text=use)],
                     "factual", "short_fact", (use, rng.choice([u for u in _USES if u != use]))),
            FactSpec("description", s_desc, f"When was {mineral} first described, and what colour is it?",
                     [f"In which year was {mineral} first described, and what is its colour?"],
                     f"{mineral} is a {colour} mineral first described in {described}.",
                     [KeyFact(text=str(described)), KeyFact(text=colour)], "descriptive", "compound",
                     (str(described), str(described + rng.choice([-22, 14, 31])))),
        ]
        entities.append(entity)
        next_id += 1

    return entities


def world_articles(entities: list[Entity]) -> list[dict[str, Any]]:
    """Articles in the same shape as the Wikipedia JSONL records."""
    return [{"id": e.article_id, "title": e.name, "url": f"synthetic://demo/{e.article_id}", "text": e.text}
            for e in entities]


def build_benchmark(entities: list[Entity], n_cases: int = 40, seed: int = 42, chunk_size: int = 320,
                    chunk_overlap: int = 60) -> list[BenchmarkCase]:
    """Sample ``n_cases`` facts and turn them into knowledge-base-aligned cases.

    The gold chunk IDs are found by locating the evidence sentence inside the
    chunks produced by the SAME splitter settings used to build the index, so
    evidence availability is 100% by construction (Eq. 3.13).
    """
    splitter = RecursiveCharacterSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks_by_article: dict[str, list[dict[str, Any]]] = {}
    for chunk in chunk_articles(world_articles(entities), splitter):
        chunks_by_article.setdefault(chunk["metadata"]["article_id"], []).append(chunk)

    rng = random.Random(seed)
    pairs = [(entity, fact) for entity in entities for fact in entity.facts]
    rng.shuffle(pairs)

    cases: list[BenchmarkCase] = []
    per_article: dict[str, int] = {}
    for entity, fact in pairs:
        if len(cases) >= n_cases:
            break
        if per_article.get(entity.article_id, 0) >= 2:  # spread cases over articles
            continue
        quote_norm = normalize_text(fact.sentence)
        gold = [c for c in chunks_by_article[entity.article_id] if quote_norm in normalize_text(c["text"])]
        if not gold:
            continue  # the sentence straddles a chunk boundary: skip, do not guess
        per_article[entity.article_id] = per_article.get(entity.article_id, 0) + 1

        fixture = None
        if fact.conflict:
            original, altered = fact.conflict
            fixture = {
                "contradictory_text": fact.sentence.replace(original, altered),
                "original_value": original,
                "conflict_value": altered,
                "provenance": "controlled synthetic intervention: one key fact of the gold evidence altered",
                "verification_note": f"Mechanically verified: only '{original}' was replaced by '{altered}'.",
                "verified": fact.sentence.replace(original, altered) != fact.sentence,
            }
        cases.append(BenchmarkCase(
            case_id="demo_" + sha1_hex(gold[0]["chunk_id"] + "|" + fact.key)[:12],
            query=fact.question,
            reference_answer=fact.answer,
            gold_evidence=[GoldEvidence(document_id=c["chunk_id"], title=entity.name, text=c["text"],
                                        supporting_quote=fact.sentence) for c in gold],
            gold_evidence_ids=[c["chunk_id"] for c in gold],
            corpus_document_ids=[c["chunk_id"] for c in gold],
            task_type=fact.task_type,
            difficulty="easy" if fact.form == "short_fact" else "medium",
            key_facts=fact.key_facts,
            metadata={
                "source": SOURCE_TAG,
                "generation_method": "template (deterministic)",
                "question_type": "single_hop",
                "question_form": fact.form,
                "entity_kind": entity.kind,
                "gold_article_ids": [entity.article_id],
                "paraphrases": fact.paraphrases,
                "conflict_fixture": fixture,
                # Template items are correct by construction; no human looked at them.
                "human_reviewed": False,
                "key_facts_reviewed": "by-construction",
            },
        ))
    return cases
