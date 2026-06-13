"""Prompt template for page-level hyper-relation extraction."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

TUPLE_DELIMITER = "<|>"
RECORD_DELIMITER = "##"
COMPLETION_DELIMITER = "<|COMPLETE|>"
DEFAULT_LANGUAGE = "the same language as the input text"
DEFAULT_ENTITY_TYPES = [
    "Entity",
    "Concept",
    "Object",
    "Actor",
    "Organization",
    "Location",
    "Time",
    "Event",
    "Process",
    "Action",
    "Method",
    "Component",
    "Attribute",
    "Value",
    "State",
    "Condition",
    "Constraint",
    "Requirement",
    "Procedure",
    "Evidence",
    "Claim",
    "Result",
]

SYSTEM_PROMPT = """\
You extract compact hyper-relations and per-relation participant entities from technical documents.
Return only the requested delimiter-based records.
"""

EXAMPLES = """\
Text: The safety valve opens when internal pressure exceeds the configured limit. The safety valve closes after pressure returns below the threshold.
Output:
("hyper-relation"<|>The safety valve opens when internal pressure exceeds the configured limit.<|>9)##
("entity"<|>Safety Valve<|>Component<|>A component that opens to relieve or control pressure.<|>95<|>valve)##
("entity"<|>Internal Pressure<|>Attribute<|>The pressure measured inside the system or container.<|>90<|>pressure)##
("entity"<|>Configured Limit<|>Constraint<|>A predefined threshold that determines when the safety valve should open.<|>85<|>limit)##
("hyper-relation"<|>The safety valve closes after pressure returns below the threshold.<|>8)##
("entity-ref"<|>Safety Valve<|>valve)##
("entity-ref"<|>Internal Pressure<|>pressure)##
("entity-ref"<|>Configured Limit<|>threshold)<|COMPLETE|>

Text: Method X [2] structures knowledge as a graph. Existing graph-based methods [2, 7] are restricted to binary relations.
Output:
("hyper-relation"<|>Method X [2] structures knowledge as a graph.<|>8)##
("entity"<|>Method X<|>Method<|>A graph-based method that structures knowledge as a graph.<|>90<|>)##
("entity"<|>Knowledge Graph<|>Concept<|>A graph-structured representation of knowledge.<|>80<|>graph)##
("hyper-relation"<|>Existing graph-based methods [2, 7] are restricted to binary relations.<|>8)##
("entity-ref"<|>Method X<|>)##
("entity"<|>Graph-Based Methods<|>Method<|>Methods that structure or process knowledge using graph representations.<|>80<|>)##
("entity"<|>Binary Relations<|>Concept<|>Relations that connect only two entities.<|>85<|>)<|COMPLETE|>
"""

PROMPT_TEMPLATE = """\
Goal-
Build the text-derived relational layer for a HyperGraph RAG system. Given a text passage and a list of entity types, divide the passage into complete knowledge segments, identify entities of those types, and preserve the relationships among those entities as hyper-relations that can later be retrieved as graph context.
Use {language} as output language.
-Entity Types-
{entity_types}
-Steps-
1. Divide the text into several complete knowledge segments. Each knowledge segment should be a self-contained semantic unit that can become one hyperedge in the HyperGraph RAG graph. Preserve citation markers in the knowledge_segment when they help identify references across segments. For each knowledge segment, extract the following information:
-- knowledge_segment: A sentence that describes the complete context, relation, claim, rule, definition, procedure, condition, or result represented by the segment.
-- completeness_score: A score from 0 to 10 indicating how complete and retrieval-useful the knowledge segment is.
Format each knowledge segment as ("hyper-relation"{tuple_delimiter}<knowledge_segment>{tuple_delimiter}<completeness_score>)
2. For each knowledge segment, independently identify all graph-worthy participant entities needed to represent that hyper-relation. Do not omit an entity from a hyper-relation only because it already appeared in another hyper-relation. Entities should be reusable anchors for retrieval and graph traversal, not entire claims. Each hyper-relation should be followed by at least two participant entity records when the text supports them.
Use the most specific local entity that participates in the segment. Do not replace a specific named method, model, variable, organization, object, or phenomenon with only a broader category or acronym when the narrower entity is clearly referenced by the segment.
3. For the first appearance of an entity in this output, write a full entity record with the following information:
- entity_name: Canonical name of the entity, use same language as input text. If English, capitalize the name.
- entity_type: Type of the entity. Must be exactly one of the provided Entity Types.
- entity_description: Comprehensive description of the entity's attributes, role, activities, or meaning within the knowledge segment.
- key_score: A score from 0 to 100 indicating the importance of the entity as a reusable graph node.
- entity_aliases: Optional semicolon-separated aliases, abbreviations, acronyms, symbols, or alternate surface forms explicitly supported by this knowledge segment. Do not invent aliases. Leave empty if none.
Format each entity as ("entity"{tuple_delimiter}<entity_name>{tuple_delimiter}<entity_type>{tuple_delimiter}<entity_description>{tuple_delimiter}<key_score>{tuple_delimiter}<entity_aliases>)
4. For later appearances of the same entity in this output, or for a candidate node that should be reused, do not repeat the full description. Write a compact entity reference immediately after the relevant hyper-relation:
("entity-ref"{tuple_delimiter}<canonical_entity_name>{tuple_delimiter}<entity_aliases_in_this_knowledge_segment>)
The canonical_entity_name must exactly match the first full entity record or the candidate node name. The aliases field should contain only aliases, abbreviations, acronyms, symbols, or alternate surface forms explicitly present in this knowledge segment. Leave empty if none.
Validity rule: Never use entity-ref for an entity that has not already appeared as a full entity record earlier in this output or as a candidate node. If there is no earlier full entity record or candidate node with the exact canonical name, emit a full entity record instead.
5. Return output in {language} as a single ordered list. For each hyper-relation, immediately list all full entity records and entity-ref records that participate in that hyper-relation before starting the next hyper-relation. Use **{record_delimiter}** as the list delimiter.
6. When finished, output {completion_delimiter}
######################
-Deduplication Tuning-
######################
The corpus is processed in chunks, so repeated concepts should keep one canonical entity name across chunks and within this output. Repeated technical terms, abbreviations, model names, variables, algorithms, section phrases, table/figure references, procedure names, and domain-specific labels should map to the same graph node when they refer to the same concept.
If a candidate node below clearly refers to the same entity, reuse its exact name in the output. Candidate nodes may come from hyper-relations that are similar to the current knowledge segment; when the current hyper-relation uses one of those participant entities, write an entity-ref with the exact candidate name instead of creating a duplicate full entity. Do not create a new spelling for the same entity. If the text introduces a narrower, broader, numbered, scoped, or materially different concept, keep it separate.
If a hyper-relation refers back to an entity through an abbreviation, citation-linked phrase, category phrase, or other clear local reference, include that canonical entity as an entity or entity-ref for that hyper-relation. Citation overlap is evidence of reference: when a named entity appears earlier with a citation marker and a later segment uses a broader phrase containing the same citation marker, include the earlier named entity as a participant if the relation applies to it. Do not substitute the broader category for the specific named entity; include the broader category only as an additional entity when it is itself graph-worthy.
Example of citation-linked reuse: if "Method X [2]" appears first and a later segment says "existing category-based methods [2, 7] are restricted to binary relations", the later segment should include ("entity-ref"{tuple_delimiter}Method X{tuple_delimiter}) and the relevant relation concepts.
{candidate_nodes}
######################
-Examples-
###################### {examples}
#############################
-Real Data-
###################### Text: {input_text} ###################### Output:
"""


def build_extraction_prompt(
    *,
    input_text: str,
    candidate_nodes: Sequence[Mapping[str, Any]] | None = None,
    language: str = DEFAULT_LANGUAGE,
    entity_types: Sequence[str] = DEFAULT_ENTITY_TYPES,
    examples: str = EXAMPLES,
) -> str:
    return PROMPT_TEMPLATE.format(
        language=language,
        entity_types=", ".join(entity_types),
        tuple_delimiter=TUPLE_DELIMITER,
        record_delimiter=RECORD_DELIMITER,
        completion_delimiter=COMPLETION_DELIMITER,
        candidate_nodes=_format_candidate_nodes(candidate_nodes or []),
        examples=examples,
        input_text=input_text,
    )


def _format_candidate_nodes(candidate_nodes: Sequence[Mapping[str, Any]]) -> str:
    if not candidate_nodes:
        return "Candidate nodes: none."
    lines = ["Candidate nodes for deduplication and entity-ref reuse:"]
    for node in candidate_nodes[:24]:
        aliases = node.get("aliases") or []
        alias_text = f" aliases={aliases}" if aliases else ""
        matched = node.get("matched_hyperedges") or []
        relation_text = ""
        if matched:
            relation_text = (
                f" similar_hyperedge={matched[0].get('description', '')}"
            )
        lines.append(
            f"- {node.get('node_id') or node.get('id')}: "
            f"{node.get('name', '')}{alias_text}; {node.get('description', '')}"
            f"{relation_text}"
        )
    return "\n".join(lines)
