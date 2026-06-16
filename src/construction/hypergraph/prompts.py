"""Prompt template for HyperGraphRAG-style text relation extraction."""

from __future__ import annotations

from typing import Sequence

TUPLE_DELIMITER = "<|>"
RECORD_DELIMITER = "##"
COMPLETION_DELIMITER = "<|COMPLETE|>"
DEFAULT_LANGUAGE = "the same language as the input text"
DEFAULT_ENTITY_TYPES = [
    "organization",
    "person",
    "geo",
    "event",
    "category",
    "concept",
    "object",
    "method",
    "component",
    "attribute",
    "value",
    "process",
    "condition",
    "result",
]

SYSTEM_PROMPT = """\
You extract hyper-relations and entities from source text for a HyperGraphRAG system.
Return only the requested delimiter-based records.
"""

EXAMPLES = """\
Text:
Method X [2] structures knowledge as a graph. Existing graph-based methods [2, 7] are restricted to binary relations.
Output:
("hyper-relation"<|>"Method X [2] structures knowledge as a graph."<|>8)##
("entity"<|>"Method X"<|>"method"<|>"Method X structures knowledge as a graph."<|>90)##
("entity"<|>"Knowledge Graph"<|>"concept"<|>"Knowledge Graph is the graph-structured representation used by Method X."<|>80)##
("hyper-relation"<|>"Existing graph-based methods [2, 7] are restricted to binary relations."<|>8)##
("entity"<|>"Graph-Based Methods"<|>"method"<|>"Graph-based methods are restricted to binary relations in the stated context."<|>80)##
("entity"<|>"Binary Relations"<|>"concept"<|>"Binary relations are the relation form that restricts existing graph-based methods."<|>85)<|COMPLETE|>

Text:
The safety valve opens when internal pressure exceeds the configured limit. The valve closes after pressure returns below the threshold.
Output:
("hyper-relation"<|>"The safety valve opens when internal pressure exceeds the configured limit."<|>9)##
("entity"<|>"Safety Valve"<|>"component"<|>"The safety valve opens to relieve or control pressure."<|>95)##
("entity"<|>"Internal Pressure"<|>"attribute"<|>"Internal pressure is compared against the configured limit."<|>90)##
("entity"<|>"Configured Limit"<|>"condition"<|>"The configured limit determines when the safety valve opens."<|>85)##
("hyper-relation"<|>"The valve closes after pressure returns below the threshold."<|>8)##
("entity"<|>"Safety Valve"<|>"component"<|>"The valve closes after pressure returns below the threshold."<|>90)##
("entity"<|>"Internal Pressure"<|>"attribute"<|>"Internal pressure returns below the threshold before the valve closes."<|>85)##
("entity"<|>"Threshold"<|>"condition"<|>"The threshold is the value below which pressure must return before closure."<|>80)<|COMPLETE|>
"""

PROMPT_TEMPLATE = """\
-Goal-
Given a text document that is potentially relevant to this activity and a list of entity types, identify all entities of those types from the text and all relationships among the identified entities.
Use {language} as output language.

-Entity Types-
{entity_types}

-Steps-
1. Divide the text into several complete knowledge segments. For each knowledge segment, extract the following information:
-- knowledge_segment: A sentence that describes the context of the knowledge segment.
-- completeness_score: A score from 0 to 10 indicating the completeness of the knowledge segment.
Format each knowledge segment as ("hyper-relation"{tuple_delimiter}<knowledge_segment>{tuple_delimiter}<completeness_score>)

2. Identify all entities in each knowledge segment. For each identified entity, extract the following information:
- entity_name: Name of the entity, use same language as input text. If English, capitalize the name.
- entity_type: Type of the entity. Prefer one of the provided entity types.
- entity_description: Comprehensive description of the entity's attributes and activities in this knowledge segment.
- key_score: A score from 0 to 100 indicating the importance of the entity in the text.
Format each entity as ("entity"{tuple_delimiter}<entity_name>{tuple_delimiter}<entity_type>{tuple_delimiter}<entity_description>{tuple_delimiter}<key_score>)

3. Return output in {language} as a single list of all the hyper-relations and entities identified in steps 1 and 2. For each hyper-relation, immediately list the entities that participate in that hyper-relation before starting the next hyper-relation. Use **{record_delimiter}** as the list delimiter.

4. When finished, output {completion_delimiter}

######################
-Examples-
######################
{examples}

#############################
-Real Data-
######################
Text: {input_text}
######################
Output:
"""


def build_extraction_prompt(
    *,
    input_text: str,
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
        examples=examples,
        input_text=input_text,
    )
