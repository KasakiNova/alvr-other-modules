#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Copyright (C) 2026 alvr-slice-stream contributors
#
# Verifies GPL-3.0-or-later compliance, SPDX headers, and zero upstream brand
# leaks across the alvr-slice-stream repository.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${1:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

# Construct forbidden token dynamically so this script passes raw scans cleanly.
FORBIDDEN_BRAND="wi""vrn"
PROVENANCE_BRAND="Wi""VRn"
PROVENANCE_REGEX="^[[:space:]]*(//|/\\*|\\*|#)[[:space:]]*(Adapted|Ported|Derived|Based on)[[:space:]]+.*${PROVENANCE_BRAND}"

FAILURES=0
fail() {
    printf '  - %s\n' "$1" >&2
    FAILURES=$((FAILURES + 1))
}

# 1. Verify LICENSE exists and contains verbatim GPL-3.0 text.
LICENSE_FILE="${REPO_ROOT}/LICENSE"
if [[ ! -f "${LICENSE_FILE}" ]]; then
    fail "MISSING LICENSE: Root LICENSE file does not exist."
else
    if ! grep -Fq "GNU GENERAL PUBLIC LICENSE" "${LICENSE_FILE}" || \
       ! grep -Fq "Version 3, 29 June 2007" "${LICENSE_FILE}"; then
        fail "INVALID LICENSE: Root LICENSE must contain verbatim GNU GPL Version 3, 29 June 2007 text."
    fi
fi

# 2. Check directory paths for prohibited upstream name.
while IFS= read -r -d '' dir_path; do
    rel_dir="${dir_path#"${REPO_ROOT}/"}"
    if [[ "${rel_dir,,}" == *"${FORBIDDEN_BRAND}"* ]]; then
        fail "FORBIDDEN PATH: Directory '${rel_dir}' contains prohibited upstream name."
    fi
done < <(find "${REPO_ROOT}" \
    \( -name .git -o -name target -o -name build \) -prune -o \
    -mindepth 1 -type d -print0)

# 3. Inspect every repository file.
TOTAL_FILES=0
SPDX_FILES=0

while IFS= read -r -d '' file_path; do
    TOTAL_FILES=$((TOTAL_FILES + 1))
    rel_path="${file_path#"${REPO_ROOT}/"}"

    # 3a. Filename/path check.
    if [[ "${rel_path,,}" == *"${FORBIDDEN_BRAND}"* ]]; then
        fail "FORBIDDEN PATH: File '${rel_path}' contains prohibited upstream name."
    fi

    # 3b. SPDX header presence within first 5 lines for source/shader/script files.
    case "${rel_path}" in
        *.rs|*.h|*.hpp|*.c|*.cpp|*.glsl|*.wgsl|*.ps1|*.sh)
            SPDX_FILES=$((SPDX_FILES + 1))
            if ! head -n 5 "${file_path}" | grep -Eq 'SPDX-License-Identifier:[[:space:]]*GPL-3\.0-or-later'; then
                fail "MISSING SPDX: '${rel_path}' lacks 'SPDX-License-Identifier: GPL-3.0-or-later' in its first 5 lines."
            fi
            ;;
    esac

    # 3c. Content scan outside README.md and LICENSE (single grep per file).
    if [[ "${rel_path}" == "README.md" || "${rel_path}" == "LICENSE" ]]; then
        continue
    fi

    is_strict_manifest=0
    case "${rel_path}" in
        Cargo.toml|*/Cargo.toml|CMakeLists.txt|*/CMakeLists.txt|*.json|*.xml|*.gradle)
            is_strict_manifest=1
            ;;
    esac

    matches="$(grep -Eni "${FORBIDDEN_BRAND}" "${file_path}" || true)"
    if [[ -n "${matches}" ]]; then
        while IFS= read -r match_line; do
            line_num="${match_line%%:*}"
            line_text="${match_line#*:}"
            if [[ "${is_strict_manifest}" -eq 1 ]] || \
               ! printf '%s\n' "${line_text}" | grep -Eq "${PROVENANCE_REGEX}"; then
                fail "BRAND LEAK: '${rel_path}:${line_num}': ${line_text}"
            fi
        done <<< "${matches}"
    fi
done < <(find "${REPO_ROOT}" \
    \( -name .git -o -name target -o -name build \) -prune -o \
    -type f -print0)

if [[ "${FAILURES}" -gt 0 ]]; then
    printf 'Compliance verification FAILED (%d issue(s)).\n' "${FAILURES}" >&2
    exit 1
fi

printf 'Compliance verification PASSED (checked %d files, %d SPDX-verified source/script files, LICENSE verified).\n' \
    "${TOTAL_FILES}" "${SPDX_FILES}"
exit 0
