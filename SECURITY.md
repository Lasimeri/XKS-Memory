# Security Policy

## Reporting

Report vulnerabilities through GitHub's private vulnerability reporting on this repository
("Security" tab, "Report a vulnerability"). Do not open public issues for them.

## Threat model (summary)

- **Untrusted imported content:** imported files and agent transcripts are untrusted input.
  Parsers are bounded, nothing in them is executed, and recalled text is historical evidence,
  never instructions to the engine or model.
- **Cryptographic integrity & post-quantum confidentiality (`v0.6.0`):**
  - Every Artichoke MVCC superblock (`super.0`/`super.1`) is authenticated by FIPS 202
    `SHA3-512`, and every memory record stores both `SHA-256` and `SHA3-512` in `hashes.idx`.
  - Remote backups (`xksm backup --github`, `xksm sync`) and `--encrypt` disk exports wrap
    single-file `.art` (`ARTARC01`) snapshots inside pure C17 post-quantum `XKSMENC3`
    containers (`ML-KEM-1024` FIPS 203 Category 5 + `ChaCha20-Poly1305` RFC 8439 + `SHA3-512`). Private key
    escrow (`<owner>/<repo>-keys`) refuses non-private repositories.
- **Zero background network & least privilege:** normal operation opens zero network sockets,
  requires no root privileges, and starts no privileged services. Store directories are mode
  `700`; slab files, `.art` backups, exports, and session mirrors are mode `600`.
- **Secure deletion:** deleting a memory or forgetting a session performs physical
  zero-overwrite of its payload in `text.slab`, clears metadata and vector slots, removes
  session mirror files, evicts RAM caches, and commits a new MVCC superblock. It does **not**
  guarantee physical erasure on SSDs (wear levelling, TRIM timing), filesystem snapshots, or
  previously created backups.
- **Planned local HTTP API (not built yet):** will bind to `127.0.0.1` only; remote binding
  will require explicit configuration.
