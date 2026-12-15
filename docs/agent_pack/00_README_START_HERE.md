# Nanvi agent pack (read me first)

Ithu unga project zip-a naan padichu ezhudhina pack. Ulle 5 files:

| File | Edhukku |
|---|---|
| 01_PROJECT_AUDIT.md | Zip-la naan kandupidichadhu (structure, duplicates, secret, degree bug, 3D gaps). Agent-um padikkalaam |
| PROPOSED_STRUCTURE.txt | Final folder structure (target) |
| 02_PROMPT_PHASE0_STRUCTURE.md | Agent prompt 1: folder align + safety (mudhalla idhu) |
| 03_PROMPT_PHASE1_DEGREE_SYMBOLS.md | Agent prompt 2: degree / diameter / plus-minus symbol bug fix |
| 04_PROMPT_PHASE2_3D_BUILD.md | Agent prompt 3: 3D model build fix |

## Order (mukkiyam)
1. Mudhalla `.env`-la irukkura GROQ key-a **rotate pannunga** (audit-la reason irukku).
2. Phase 0 prompt-a agent-ku kudunga. Adhu mudhalla **report mattum** tharum, neenga approve pannina piragu dhaan files move pannum.
3. Phase 1 (symbols). Idhu dhaan "degree puriyala" prachanai.
4. Phase 2 (3D). Phase 1 mudiyara varai thodanga vendaam, because 3D angle values-a parser kuduthaal dhaan.

Ovvoru phase-kum agent-kitta "report first, approval, then apply" nu prompt-laye irukku.

## Naan seyyaadhadhu (nermaiyaa)
- Unga app-a run pannala, full tests odala (dependencies illa). Parser mattum import panni oru sila strings test pannen.
- 8000 files-la ellaathaiyum padikkala. Structure, git state, parser, build3d, features, ingest mattum paathen.
- Code-a naan restructure pannala. Adhu agent-ku, git-oda, tests-oda dhaan.
