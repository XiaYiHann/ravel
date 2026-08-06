# Data and model boundary

The default commands generate a logistic Bradley--Terry world locally. The
public export contains no raw preference records, externally prepared features,
RewardBench rows, model weights or private caches.

A future real-data adapter would require independently reviewed dataset terms,
revision and split identifiers, hashes and provenance. Missing inputs must fail
closed rather than trigger a fallback download or substitute model.
