# Writing

recsyslearn is read as much as it is run: a number is only useful if the text around it
says what it means and where it comes from. These rules apply to every piece of prose in
the repository: docstrings and documentation comments, `docs/**`, `README.rst`, the
guides, `CONTRIBUTING.md`, `AGENTS.md`, the review skill, and the comments of tests that
quote a paper. Reviewers cite them as `docs/development/writing.md › <heading>`.

## Language

- **American English**, the convention of NumPy, SciPy, pandas and scikit-learn, whose
  readers are ours.
- Recurring words have one spelling:

  | Write | Not |
  | --- | --- |
  | normalize, normalized, normalization | normalise, normalised, normalisation |
  | behavior | behaviour |
  | neighbor | neighbour |
  | license (noun and verb) | licence |
  | catalog | catalogue |
  | labeling, labeled | labelling, labelled |
  | modeling | modelling |
  | analyze | analyse |
  | -ize, -ization (parallelize, anonymize, summarize, emphasize, penalize, marginalize, serialize) | -ise, -isation |

  Names and quotations keep their own spelling: the title of a paper, the name of a
  workshop, a sentence quoted from a source.
- Plain, precise sentences. One term for one concept: once a quantity is called
  "relevant items", it is not called "positives" two lines later.
- Spelling, grammar and punctuation are checked like code. A sentence whose meaning a
  reader could get wrong is a defect, not a matter of style.

## Names and notation

The docstrings, `docs/methodology.rst`, the user guide and the API reference use the
same names and symbols.

- **Metrics.** The name in prose and the short form, always written the same way:

  | Name | Short form |
  | --- | --- |
  | normalized discounted cumulative gain | nDCG\@k (DCG\@k, IDCG\@k for its parts) |
  | mean average precision | MAP\@k (AP\@k for one user) |
  | precision | P\@k |
  | recall | R\@k |

  A cutoff replaces `k` (`nDCG@10`); a table of results may use the column names the
  library returns (`ndcg`, `map`), which are identifiers, not prose.
- **Symbols**, as defined at the top of `docs/methodology.rst`:

  | Symbol | Meaning |
  | --- | --- |
  | `U`, `I` | the users and the items |
  | `u`, `i` | a user, an item |
  | `k` | the cutoff |
  | `L_u` | the recommendation list of `u`, cut at `k` |
  | `pos_u(i)` | the position (1 = best) of `i` in `L_u` |
  | `Rel_u` | the relevant items of `u` in the ground truth |
  | `rel_u(i)` | the relevance of `i` for `u` |

  A new symbol is defined where it is first used, and is added here if more than one
  function uses it. Logarithms are in base 2 unless stated.

## reStructuredText

Sphinx builds `docs/` with `-W`, and `docs/_ext/rendering_checks.py` turns the silent
defects below into warnings, so the build fails on them. Avoid them while writing:

- **`@` outside math.** docutils reads `MAP@20` as an email address and renders a
  `mailto:` link. Write `MAP\@20`, `nDCG\@k`, or put the expression in `:math:`.
- **Math** only inside `:math:` or `.. math::`. A LaTeX command in plain text (`\frac`,
  `\log`) is shown as it is typed.
- **Roles** need both backticks: `` :func:`~recsyslearn.accuracy.ndcg` ``. A role with a
  broken backtick is shown as literal text, and an unresolved reference is a warning
  (`nitpicky` is on).
- **Inline literals** are never empty.
- **Markdown** (`*.md`) is not built: preview it on GitHub.

## References

- Every reference gives the authors, the title, the venue and the year, and a DOI or a
  stable URL when one exists (`docs/methodology.rst` › References is the model). The key
  is the first author and the year (`[Tamm2021]`).
- A claim about a source names the place it comes from: section, equation, table or
  figure, numbered as in the version linked.
- A number attributed to a paper is copied as printed, with its table, and is checked
  against the paper itself, not only against a repository or another paper that quotes
  it.
- A statement about another paper or library (what it computes, what it shows) is one
  its source supports. When it rests on more than the cited text (a repository, an
  experiment of ours), the sentence says so.

## Review

The review skill (`.agents/skills/review/SKILL.md`, reviewer Documentation) checks the
rules of this guide on the prose a change adds or modifies. On the severity scale of
`AGENTS.md` › Review:

| Defect | Level |
| --- | --- |
| A statement about a paper that the paper contradicts: wrong number, wrong claim, wrong section, equation or table | Mountain |
| A rendering defect; a reference with missing or wrong bibliographic data; a term, a spelling or a notation contrary to this guide | Boulder |
| A spelling or grammar error that does not change the meaning | Dust |
