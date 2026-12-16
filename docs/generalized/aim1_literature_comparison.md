# Aim 1 literature comparison

This is a scoped comparison, not an exhaustive priority search or a proof review.

- [Manceau et al. 2021](https://pubmed.ncbi.nlm.nih.gov/32739241/) derive
  ancestral population distributions conditional on a reconstructed tree and
  occurrence record. This is the direct predecessor for the population
  smoothing calculations. The code also handles the documented survey and
  cumulative count schedules.
- [Gupta et al. 2020](https://www.normalesup.org/~manceau/files/GuptaEtAl_2020_preprint.pdf)
  derive the joint tree and occurrence density for a homogeneous model.
  Comparisons require matching removal, root conditioning and tree measure.
- [Zarebski et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8903285/)
  introduce the TimTam approximation for joint phylogenetic and epidemiological
  data. [Zarebski et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12134936/)
  develop inference with genomic and time series data. The aggregation study
  here compares the specified count and scheduled laws under matched rates.
  It does not reproduce a complete TimTam analysis or establish comparative
  runtime or parameter recovery on its empirical datasets.

- [Birth and death processes in phylogenetics and population genetics](https://pmc.ncbi.nlm.nih.gov/articles/PMC11867164/)
  reviews linear birth–death population laws and ancestral trees. The basic
  branching PGFs and tree conventions therefore belong to an established field.
- [The probability distribution of the reconstructed phylogenetic tree with occurrence data](https://www.sciencedirect.com/science/article/pii/S0022519319304849)
  derives a homogeneous model tree and occurrence density. The present code also
  handles documented time varying rates and cumulative windows; this comparison
  does not establish priority for those extensions.
- [Fast and accurate computation of divided differences](https://drna.padovauniversitypress.it/system/files/papers/Zivcovich_2019_FAC.pdf)
  uses complete homogeneous polynomials in divided difference computation.
  The basis identities should be treated as established tools; the application
  to these observation recursions is the implementation under study.
- [Minimal positive realizations: A survey](https://www.sciencedirect.com/science/article/pii/S0005109822002758)
  reviews positive realization and Hankel rank. The measured dimensions and
  static examples here do not establish general minimality or novelty.

An independent mathematical review and a broader search of related work remain
necessary before making priority, completeness or general superiority claims.
