import asyncio
import os
from typing import Any, List, Dict

from json_repair import repair_json
from pyoxigraph import Store, RdfFormat

from openjiuwen.core.common.exception.codes import StatusCode
from openjiuwen.core.common.exception.errors import BaseError, build_error
from openjiuwen.core.common.logging import logger
from openjiuwen.core.retrieval.common.document import TextChunk
from openjiuwen.core.retrieval.common.triple import Triple
from openjiuwen.core.retrieval.indexing.processor.extractor.base import Extractor


class TwoStepOntologyExtractor(Extractor):

    def __init__(
        self,
        llm_client: Any,
        model_name: str,
        ontology_name: str,
        ontology_path: str | None = None,
        ontology_mode: str | None = "",
        temperature: float = 0.0,
        max_concurrent: int = 50,
          
    ):
        self.llm_client = llm_client
        self.model_name = model_name
        self.ontology_name = ontology_name
        self.ontology_path = ontology_path
        self.temperature = temperature
        self.limiter = asyncio.Semaphore(max_concurrent)

        self.ontology_mode = ontology_mode

        self.ontology_classes = []
        self.ontology_properties = []

        self.class_info = {}
        self.property_restriction = ""

        if ontology_path:
            valid_extensions = (".nt", ".ttl")
            if not ontology_path.lower().endswith(valid_extensions):
                raise ValueError(
                    "Ontology file must be either .nt or .ttl"
                )
            # -------------------------------------------------
            # Check file existence
            # -------------------------------------------------
            if not os.path.isfile(ontology_path):
                raise FileNotFoundError(
                    f"Ontology file does not exist: {ontology_path}"
                )

            self._load_ontology()

    # =========================================================
    # PUBLIC API
    # =========================================================
    async def extract(self, chunks: List[TextChunk], **kwargs) -> List[Triple]:

        async def process(chunk: TextChunk):
            async with self.limiter:
                try:
                    entities = await self._extract_entities(chunk)
                    triples = await self._extract_relations(chunk, entities)
                    return triples

                except BaseError:
                    raise
                except Exception as e:
                    raise build_error(
                        StatusCode.RETRIEVAL_KB_TRIPLE_EXTRACTION_PROCESS_ERROR,
                        error_msg=f"{chunk.id_}: {e}",
                        cause=e,
                    )

        tasks = [asyncio.create_task(process(c)) for c in chunks]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_triples = []
        first_error = None

        for r in results:
            if isinstance(r, Exception):
                if not first_error:
                    first_error = r
                continue
            all_triples.extend(r)

        if first_error:
            raise first_error

        return all_triples

    # =========================================================
    # STEP 1 — ENTITY Recognition
    # =========================================================
    async def _extract_entities(self, chunk: TextChunk) -> List[Dict]:

        prompt = self._build_entity_prompt(
            chunk.text,
            chunk.metadata.get("title", "")
        )

    

        completion = await self.llm_client.invoke(
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
        )

        entities, success = self._parse_entities(completion.content)

        if not success:
            raise build_error(
                StatusCode.RETRIEVAL_KB_TRIPLE_EXTRACTION_PROCESS_ERROR,
                error_msg=f"{chunk.id_}: entity extraction failed",
            )

        return entities

    def _build_entity_prompt(self, passage: str, title: str) -> str:

        ontology_section = "Given Ontology: "+self.ontology_name + " "

        if self.ontology_classes:
            if self.ontology_mode=="ontology_constraints" and self.class_info:
                enriched_lines = []
                for c in self.ontology_classes:
                    info = self.class_info.get(c, {})
                    subclass = info.get("subclassof", "None")
                    comment = info.get("comment", "")
                    short_desc = " ".join(comment.split()[:20])

                    enriched_lines.append(
                        f"{c} subclassof: {subclass}\n{short_desc}"
                    )

                ontology_section += f"""
Allowed Classes:
{chr(10).join(enriched_lines)}

Use ONLY these classes when possible.
"""
            else:
                ontology_section += f"""
Allowed Classes:
{chr(10).join("- " + c for c in self.ontology_classes)}

Use ONLY these classes when possible.
"""

        return f"""
please find all the entities  (including inferred ones) for the following text using the given ontology classes.

Return JSON:
{{
  "entities": [
    {{
      "uri": "uri",
      "label": "human readable name",
      "class": "ontology_class"
    }}
  ]
}}

Rules:
- Please be as precise as you can by extracting as much entities as you can, there is no need to include the superclasses for each entity.
- Each entity MUST have a uri (its suffix contains the label), a label, and a  class
- Use ontology classes if provided
- Do not use prefixes for uris, classes
- No duplicates
- JSON only

{ontology_section}

Title:
{title or "Untitled"}

Passage:
{passage}
"""

    def _parse_entities(self, content: str) -> tuple[List[Dict], bool]:
        try:
            content = content.strip()
            if content.startswith("```"):
                content = "\n".join(content.split("\n")[1:-1])

            parsed = repair_json(content, return_objects=True)

            if not isinstance(parsed, dict):
                return [], False

            entities = parsed.get("entities")
            if not isinstance(entities, list):
                return [], False

            clean = []
            for e in entities:
                if not isinstance(e, dict):
                    continue
                if not all(k in e for k in ("uri", "label", "class")):
                    continue
                clean.append({
                    "uri": str(e["uri"]).strip(),
                    "label": str(e["label"]).strip(),
                    "class": str(e["class"]).strip(),
                })

            return clean, True

        except Exception as e:
            logger.error(f"Entity parsing failed: {e}")
            return [], False

    # =========================================================
    # STEP 2 — RELATIONS
    # =========================================================
    async def _extract_relations(self, chunk: TextChunk, entities: List[Dict]) -> List[Triple]:
        if(self.ontology_mode=="ontology_constraints"):
            valid_props = self._get_valid_properties(entities)
            self.property_restriction = "\n".join(
                f"- {p['property']} (domain={p['domain']}, range={p['range']})"
                for p in valid_props
            )
        prompt = self._build_relation_prompt(
            chunk.text,
            chunk.metadata.get("title", ""),
            entities
        )

        print(prompt)
        completion = await self.llm_client.invoke(
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
        )

        triples, success = self._parse_triples(
            completion.content,
            chunk.doc_id,
            chunk.id_
        )

        if not success:
            raise build_error(
                StatusCode.RETRIEVAL_KB_TRIPLE_EXTRACTION_PROCESS_ERROR,
                error_msg=f"{chunk.id_}: relation extraction failed",
            )

        return triples

    def _build_relation_prompt(self, passage: str, title: str, entities: List[Dict]) -> str:

        entity_block = "\n".join(
            f"- {e['uri']} (label={e['label']}, class={e['class']})"
            for e in entities
        )

        ontology_section = f"Ontology: {self.ontology_name}"

        if(self.ontology_mode=="ontology_constraints"):
            ontology_section += f"""

            Candidate Properties (with domain and range):
            {self.property_restriction}

            Use ONLY the relevant properties
            """
        
        elif self.ontology_properties:
            ontology_section += f"""

             Candidate Properties:
            {chr(10).join("- " + p for p in self.ontology_properties)}

            Use ONLY the relevant properties
            """

        return f"""


Please produce  all the  relationships  (including inferred ones from the text) and then the triples of the text"
between the entities by using the same URIs for the entities "
                      
Entities:
{entity_block}

Return JSON:
{{
  "triples": [
    ["subject", "predicate", "object (entities or literals)"]
  ]
}}

Rules:
- Include rdf:type triples using the provided classes (as objects)
- Use the ontology properties as predicates
- Do not use prefixes for the properties
- JSON only
{ontology_section}

Title:
{title or "Untitled"}

Passage:
{passage}
"""

    # =========================================================
    # TRIPLE PARSER
    # =========================================================
    def _parse_triples(self, content: str, doc_id: str, chunk_id: str):
        try:
            content = content.strip()
            if content.startswith("```"):
                content = "\n".join(content.split("\n")[1:-1])

            parsed = repair_json(content, return_objects=True)

            triple_list = parsed.get("triples", []) if isinstance(parsed, dict) else parsed

            triples = []
            for t in triple_list:
                if isinstance(t, (list, tuple)) and len(t) >= 3:
                    triples.append(
                        Triple(
                            subject=str(t[0]),
                            predicate=str(t[1]),
                            object=str(t[2]),
                            metadata={"doc_id": doc_id, "chunk_id": chunk_id},
                        )
                    )

            return triples, True

        except Exception as e:
            logger.error(f"Triple parsing failed: {e}")
            return [], False

    # =========================================================
    # ONTOLOGY LOADER
    # =========================================================
    def _load_ontology(self):
        try:
            store = Store()
            if(self.ontology_path.endswith("nt")):
                with open(self.ontology_path, "rb") as f:
                    store.load(
                        f,
                        format=RdfFormat.N_TRIPLES
                    )
            elif(self.ontology_path.endswith("ttl")):
                with open(self.ontology_path, "rb") as f:
                    store.load(
                        f,
                        format=RdfFormat.TURTLE
                    )
            classes = set()
            properties = set()

            # ORIGINAL QUERY (UNCHANGED)
            class_query = """
            SELECT ?c WHERE {
                { ?c a <http://www.w3.org/2000/01/rdf-schema#Class> }
                UNION
                { ?c a <http://www.w3.org/2002/07/owl#Class> }
            }
            """


            class_info_query = """
            SELECT ?c ?parent ?comment WHERE {
                { ?c a <http://www.w3.org/2000/01/rdf-schema#Class> }
                UNION
                { ?c a <http://www.w3.org/2002/07/owl#Class> }
                OPTIONAL { ?c <http://www.w3.org/2000/01/rdf-schema#subClassOf> ?parent }
                OPTIONAL { ?c <http://www.w3.org/2000/01/rdf-schema#comment> ?comment }
            }
            """

            prop_query = """
            SELECT ?p WHERE {
                { ?p a <http://www.w3.org/1999/02/22-rdf-syntax-ns#Property> }
                UNION
                { ?p a <http://www.w3.org/2002/07/owl#ObjectProperty> }
                UNION
                { ?p a <http://www.w3.org/2002/07/owl#DatatypeProperty> }
            }
            """
            for row in store.query(class_query):
                classes.add(self.shorten(str(row["c"])))

            for row in store.query(class_info_query):
                c = self.shorten(str(row["c"]))
                parent = self.shorten(str(row["parent"])) if row["parent"] else "None"
                comment = str(row["comment"]) if row["comment"] else ""

                self.class_info[c] = {
                    "subclassof": parent,
                    "comment": comment
                }

            for row in store.query(prop_query):
                properties.add(self.shorten(str(row["p"])))

            self.ontology_classes = sorted(classes)
            self.ontology_properties = sorted(properties)

        except Exception as e:
            logger.warning(f"Failed to load ontology: {e}")


    def shorten(self, uri: str) -> str:
        return uri.split("#")[-1].split("/")[-1].replace(">", "")

   
    def _get_valid_properties(self, entities: List[Dict]) -> List[Dict]:
        try:
            store = Store()

            if(self.ontology_path.endswith("nt")):
                with open(self.ontology_path, "rb") as f:
                    store.load(
                        f,
                        format=RdfFormat.N_TRIPLES
                    )
            elif(self.ontology_path.endswith("ttl")):
                with open(self.ontology_path, "rb") as f:
                    store.load(
                        f,
                        format=RdfFormat.TURTLE
                    )
            # ---------------------------------------------------------
            # Collect entity classes
            # ---------------------------------------------------------
            entity_classes = {
                e["class"].strip()
                for e in entities
                if isinstance(e, dict) and "class" in e
            }

            # ---------------------------------------------------------
            # Build subclass graph
            # child -> direct parents
            # ---------------------------------------------------------
            subclass_query = """
            SELECT ?child ?parent WHERE {
                ?child <http://www.w3.org/2000/01/rdf-schema#subClassOf> ?parent .
            }
            """

            subclass_map = {}

            for row in store.query(subclass_query):
                child = self.shorten(str(row["child"]))
                parent = self.shorten(str(row["parent"]))

                subclass_map.setdefault(child, set()).add(parent)

            # ---------------------------------------------------------
            # Compute transitive closure
            # so Student -> Person -> Agent becomes:
            # Student => {Person, Agent}
            # ---------------------------------------------------------
            closure_cache = {}

            def get_all_superclasses(cls_name):
                if cls_name in closure_cache:
                    return closure_cache[cls_name]

                visited = set()
                stack = list(subclass_map.get(cls_name, set()))

                while stack:
                    current = stack.pop()

                    if current not in visited:
                        visited.add(current)
                        stack.extend(subclass_map.get(current, set()))

                closure_cache[cls_name] = visited
                return visited

            # ---------------------------------------------------------
            # subclass-or-equal reasoning
            # ---------------------------------------------------------
            def is_compatible(entity_cls, ontology_cls):
                return (
                    entity_cls == ontology_cls or
                    ontology_cls in get_all_superclasses(entity_cls)
                )

            # ---------------------------------------------------------
            # Query ontology properties
            # ---------------------------------------------------------
            query = """
            SELECT ?p ?domain ?range WHERE {
                ?p a ?type .

                FILTER(
                    ?type = <http://www.w3.org/2002/07/owl#ObjectProperty> ||
                    ?type = <http://www.w3.org/2002/07/owl#DatatypeProperty> ||
                    ?type = <http://www.w3.org/1999/02/22-rdf-syntax-ns#Property>
                )

                OPTIONAL {
                    ?p <http://www.w3.org/2000/01/rdf-schema#domain> ?domain
                }

                OPTIONAL {
                    ?p <http://www.w3.org/2000/01/rdf-schema#range> ?range
                }
            }
            """

            valid_props = []

            for row in store.query(query):

                p = self.shorten(str(row["p"]))

                domain = (
                    self.shorten(str(row["domain"]))
                    if row["domain"] else None
                )

                range_ = (
                    self.shorten(str(row["range"]))
                    if row["range"] else None
                )

                # Skip properties without domain
                if not domain:
                    continue

                # -----------------------------------------------------
                # DOMAIN REASONING
                # Accept if ANY entity class is:
                #   same as domain
                #   OR subclass of domain
                # -----------------------------------------------------
                domain_matches = any(
                    is_compatible(entity_cls, domain)
                    for entity_cls in entity_classes
                )

                if not domain_matches:
                    continue

                # -----------------------------------------------------
                # Skip properties without range
                # -----------------------------------------------------
                if range_ is None:
                    continue

                # -----------------------------------------------------
                # DATATYPE PROPERTY
                # -----------------------------------------------------
                is_literal = (
                    "XMLSchema" in str(row["range"]) or
                    "Literal" in str(row["range"])
                )

                if is_literal:
                    valid_props.append({
                        "property": p,
                        "domain": domain,
                        "range": "Literal"
                    })
                    continue

                # -----------------------------------------------------
                # OBJECT PROPERTY RANGE REASONING
                # Accept if ANY entity class is:
                #   same as range
                #   OR subclass of range
                # -----------------------------------------------------
                range_matches = any(
                    is_compatible(entity_cls, range_)
                    for entity_cls in entity_classes
                )

                if range_matches:
                    valid_props.append({
                        "property": p,
                        "domain": domain,
                        "range": range_
                    })

            print("====== VALID PROPERTIES ======")

            for vp in valid_props:
                print(vp)

            print("================================")

            return valid_props

        except Exception as e:
            logger.warning(f"Property filtering failed: {e}")
            return []