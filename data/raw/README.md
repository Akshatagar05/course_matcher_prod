# raw/

Drop your source exports here, one subfolder per source. The subfolder
name is used as the `source` tag (and picks a sensible default
`source_type`, e.g. `aws` -> official, `udemy` -> aggregator) unless the
file itself already has `source` / `source_type` columns, which always
win.

    raw/
      coursera/
        batch1.csv
        batch2.json
      udemy/
        export.xlsx
      aws/
        catalog.json
      oracle/
        catalog.csv
      ibm/
        catalog.csv
      cisco/
        catalog.csv
      google/
        catalog.csv
      role_skill_mapping/       <- special-cased: taxonomy, not courses
        taxonomy.csv

Official-vendor sources currently onboarded: `oracle` (Oracle University),
`aws` (AWS Skill Builder), `ibm` (IBM SkillsBuild), `cisco` (Cisco
Networking Academy), `google` (Google Skills Boost) -- each defaults to
`source_type = official` from the folder name alone. `coursera` and
`udemy` remain `aggregator`. Whatever spelling a source file's own
`provider` column uses ("AWS", "Amazon Web Services", "AWS Skill
Builder", ...) is folded into one canonical name automatically -- see
`src/course_matcher/ingestion/provider_registry.py` for the full alias
list and how to onboard the next provider.

Supported file types: whatever `SUPPORTED_EXTENSIONS` in
`src/course_matcher/ingestion/readers.py` lists (csv/json/xlsx/txt as of
this writing).

Recognized course columns (case/spacing-tolerant -- see
`src/course_matcher/ingestion/column_aliases.py` for the full alias
list): `course_id` (auto-derived from `course_url` if absent),
`title`/`course_name`, `description`, `source`/`platform`, `provider`,
`rating`, `review_count`, `url`/`course_url`, `duration`,
`paid_unpaid`, `certification`, `level`, `language`, `instructors`, and
`tags` -- which also absorbs `skills_covered` and `searched_skill` if
present, since those carry the same information under a scraper-specific
name.

Then run:

    python main.py
    # or, for just this step:
    course-matcher ingest-raw raw/

Empty subfolders are skipped safely, so it's fine to keep only the
sources you actually use. Add more subfolders as you onboard new
sources -- no code changes required unless you want a custom default
`source_type` (see `DEFAULT_SOURCE_TYPES` in
`src/course_matcher/ingestion/raw_folder.py`).
