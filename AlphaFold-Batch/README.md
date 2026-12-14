# AlphaFold-Batch

Many AlphaFold 3 predictions in one GPU job, with AlphaFast: the search (MMseqs2) and the prediction both run on the GPU.
One search serves all different sequences, so a batch is much cheaper than separate runs. For a single prediction, or for
AlphaFold 2, use the AlphaFold environment.

## Create

- **FASTA file**: one or more proteins, one record per prediction (a single record is fine), named
  after the first word of its '>' line. Chains of a complex are separated by ":".
- **Screen against a target** (with a FASTA file): the target's chains are added to every prediction (chain A,
  ...), and the results are ranked by the ipTM between the target and the protein.
- **Folder of AlphaFold 3 JSON files**: also ligands, DNA, RNA, modifications. RNA is searched on the CPU and is slow.

make_inputs.py checks everything before the job is queued and writes inputs/<name>.json, with the seeds in the file.
The preview shows the number and sizes of the predictions and a rough run time, which is also the default request (twice
the expected time, 2 to 48 hours). Resources: 16 cores per GPU, 128 GB for the first GPU and 64 GB for
every next one, unless the site file says otherwise.

## The job

jobscripts/alphafold-batch.job runs run_batch.py (copied to .drona/). The inputs are divided over the GPUs by expected
work. Every GPU takes its share in parts of 200: search, then predict, small ones first.

- output/<name>/: AlphaFold 3's files, <name>_model.cif is the best model
- results.csv (kept up to date), results.zip (at the end: the table, the best models and their scores)
- logs/: AlphaFast's own output per GPU, part and step; out.<job> has one line per prediction
- .drona/batch_status.json: what the Manage page shows

Failures: an input AlphaFold cannot read is left out of the search; a failed prediction is skipped; when the program
stops, the prediction it was working on is marked failed and the others go on. The job succeeds when at least one
prediction is done. When a search fails for another reason, all inputs of that part are marked failed.

## Manage

While a new batch waits in the queue, one line replaces the cards (afb_left = "wait"); a continued batch keeps showing
its results.

PROGRESS (counts, time left, what failed and why), RESULTS SUMMARY (how many predictions are high, grey zone or low, and
the scores of the one chosen in the ranking), RANKING (click a row for the structure viewer), DOWNLOAD RESULTS, the
shared job cards, and CONTINUE THE BATCH when something is not finished: the same job again, if wanted with another GPU
type or run time. Finished predictions and searches are kept.

FREE UP SPACE, when the job has ended: clean_batch.py removes output/<name>/<name>_data.json (alignments and templates) of
finished predictions. Failed and unfinished ones keep theirs, so Continue still works; structures, scores and downloads stay.

## Set up on a cluster

configuration/README: the site file with the AlphaFast image and databases. AlphaFast runs with Singularity (.sif image) or
with Slurm's Pyxis plugin (.sqfs image). The GPU types come from Drona's site file
(`<site_dir>/<cluster>/slurm_gpu_types.json`, shared `drona_slurm_gpu_types.sh`); runtime_support has the cluster's Slurm limits.
