#!/usr/bin/env nextflow
/*
 * te-annot: per-base transposable element annotation of Nanopore reads
 * hg38 + RepeatMasker labels -> 2 kb windows with simulated ONT errors -> CNN + BiLSTM -> metrics + figure
 */

process MAKE_WINDOWS {
    tag "${name}"

    input:
    tuple val(name), val(chroms), val(n_windows), val(error_rate), val(seed)
    path genome
    path fai
    path labels
    path script

    output:
    path "${name}.npz"

    script:
    """
    python ${script} ${genome} ${labels} ${name}.npz ${chroms} ${n_windows} ${error_rate} ${seed}
    """
}

process TRAIN {
    publishDir params.outdir, mode: 'copy'

    input:
    path windows
    path script

    output:
    path 'model.pt',     emit: model
    path 'metrics.json', emit: metrics
    path 'train.log',    emit: train_log

    script:
    """
    set -o pipefail
    python -u ${script} . . ${params.epochs} | tee train.log
    """
}

process FIGURES {
    publishDir params.outdir, mode: 'copy'

    input:
    path metrics
    path train_log
    path script

    output:
    path 'results.png'

    script:
    """
    python ${script} .
    """
}

workflow {
    genome = file(params.genome, checkIfExists: true)
    fai    = file("${params.genome}.fai", checkIfExists: true)
    labels = file(params.labels, checkIfExists: true)

    // same seed for the two test sets -> identical windows, with and without errors (paired comparison)
    sets = Channel.of(
        ['train',      params.train_chroms, params.n_train, params.error_rate, 1],
        ['val',        params.val_chroms,   params.n_val,   params.error_rate, 2],
        ['test_ont',   params.test_chroms,  params.n_test,  params.error_rate, 3],
        ['test_clean', params.test_chroms,  params.n_test,  0,                 3]
    )

    windows = MAKE_WINDOWS(sets, genome, fai, labels, file("${projectDir}/src/make_windows.py"))
    TRAIN(windows.collect(), file("${projectDir}/src/train.py"))
    FIGURES(TRAIN.out.metrics, TRAIN.out.train_log, file("${projectDir}/src/figures.py"))
}
