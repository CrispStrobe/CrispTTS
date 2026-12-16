import os

# The suite mocks the crispasr CLI. With the crispasr package installed, the
# default engine would load real models instead, so tests opt into the
# in-process engine explicitly (see TestCrispASRLibraryEngine).
os.environ.setdefault("CRISPTTS_CRISPASR_ENGINE", "cli")
