"""Short manuscript labels for circuit features. Figure I.1 pairs these names with feature IDs."""
READS = {
    826: "Pronoun",
    1208: "Starter",
    1984: "Indefinite article",
    15: "Article context",
    1421: r"\textit{in $\langle$article$\rangle$}",
    1930: "How/manner",
    1471: "… what …",
}
WRITES = {
    247: "Initial pronoun",
    1580: "Noninitial pronoun",
    519: "Initial ``The''",
    1397: "General article",
    1506: r"\textit{in a/an}",
    1688: "Manner/interrogative-clauses",
    676: "How",
}


def read_name(index):
    return READS[index]


def gemma_read_tex(label, *, diagram=False):
    """Use the descriptive read name in Figure I.1 and the ellipsis label in Table I.2."""
    if label == READS[1471]:
        return r"Embedded \textit{what}" if diagram else r"\textit{\ldots what \ldots}"
    return label


def write_name(index):
    return WRITES[index]
