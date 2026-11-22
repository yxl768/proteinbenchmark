"""Archive public primary XML for the four existing gate definitions.

Run with network access. Challenge pages and bibliographic-only responses are not
accepted as full text. This creates new evidence; existing caches stay unchanged.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from .io import ROOT, dump, sha256, stamp

SOURCES = [
    ("moda", "10.3389/fmicb.2022.903146"),
    ("potf", "10.1016/j.jbc.2021.101419"),
    ("liv", "10.1021/acsomega.5c12025"),
    ("mbp", "10.7554/eLife.37248"),
]


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "ConformationGroundingEvidence/1.0"})
    with urllib.request.urlopen(request, timeout=40) as r:
        return r.read(), {"requested_url": url, "resolved_url": r.url,
                          "content_type": r.headers.get("Content-Type"), "retrieved_at_utc": stamp()}


def validate_xml(body, doi):
    root = ET.fromstring(body)
    if root.tag != "article":
        raise ValueError("Not a JATS article")
    ids = ["".join(e.itertext()).lower() for e in root.findall("./front/article-meta/article-id")
           if e.get("pub-id-type") == "doi"]
    if doi.lower() not in ids:
        raise ValueError("DOI mismatch")
    section = root.find("body")
    if section is None or len("".join(section.itertext())) < 1000:
        raise ValueError("Full article body absent")
    return {"title": "".join(root.find("./front/article-meta/title-group/article-title").itertext()),
            "body_characters": len("".join(section.itertext())),
            "sections": len(section.findall(".//sec")),
            "doi": doi, "validation": "JATS article, exact DOI and substantive body verified"}


def main():
    out = ROOT / "resources/week1_literature_fulltext_20261023"
    if (out / "archive.lock.json").exists():
        raise SystemExit("Archive already locked; use a new version")
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for key, doi in SOURCES:
        record = {"id": key, "doi": doi}
        try:
            url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
                {"query": 'DOI:"' + doi + '"', "format": "json", "pageSize": 10})
            data, provenance = get(url)
            (out / (key + ".search.json")).write_bytes(data)
            dump(out / (key + ".search.source.json"), provenance)
            hits = [r for r in json.loads(data)["resultList"]["result"]
                    if r.get("doi", "").lower() == doi.lower() and r.get("pmcid")]
            if not hits:
                raise ValueError("No exact DOI open-access PMC record")
            pmcid = hits[0]["pmcid"]
            xml, source = get("https://www.ebi.ac.uk/europepmc/webservices/rest/" + pmcid + "/fullTextXML")
            record.update(validate_xml(xml, doi))
            path = out / (key + ".xml")
            path.write_bytes(xml)
            record.update(status="verified_fulltext_archived", pmcid=pmcid,
                          path=path.relative_to(ROOT).as_posix(), sha256=sha256(path), bytes=len(xml))
            dump(out / (key + ".xml.source.json"), {**source, **record})
        except Exception as error:
            record.update(status="not_archived", error=f"{type(error).__name__}: {error}")
        results.append(record)
        print(key, record["status"], record.get("error", ""), flush=True)
    dump(out / "manifest.json", {"created_at_utc": stamp(), "records": results,
          "verified_fulltexts": sum(r["status"] == "verified_fulltext_archived" for r in results),
          "scope": "Source archive, not evidence of human reading or independent experimental reproduction"})
    dump(out / "archive.lock.json", {"files": {p.name: sha256(p) for p in out.iterdir() if p.is_file()},
                                     "script_sha256": sha256(__file__)})


if __name__ == "__main__":
    main()
