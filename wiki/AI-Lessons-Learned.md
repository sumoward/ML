# AI Lessons Learned — ML

This page captures what I learned while building, modernizing, and testing **ML** with AI coding tools.

## Key Takeaways

- Replacing `pickle` persistence with JSON eliminated unsafe deserialization while making intermediate datasets human-inspectable.
- Using AI to audit integer-handling bugs and multi-row student grouping caught silent data-shaping errors in the original script.
- Adding deterministic seeds and automated tests turned ad-hoc notebook-style scripts into reproducible experiments.

## Workflow Notes

- I keep verification automated (unit tests, linters, or offline checks) so AI-assisted changes are validated objectively rather than by eye.
- I review security-sensitive paths—credentials, proxy headers, serialization, and file I/O—explicitly before publishing a repository.
