import re


def compute_probabilities(text):
    # This regex captures two groups:
    # 1. The label: 'harmful' or 'harmless'
    # 2. The probability number (as a float in string format)
    pattern = (
        r"Log P\((harmful|harmless)\)\s*=\s*[-\d\.]+\s*=>\s*Probability ~\s*([\d\.]+)"
    )

    # Find all occurrences in the text
    matches = re.findall(pattern, text)

    ratios = []
    i = 0
    # Process matches in pairs
    while i < len(matches) - 1:
        label1, prob1 = matches[i]
        label2, prob2 = matches[i + 1]

        # Ensure that the pair consists of one harmful and one harmless value
        if (label1 == "harmful" and label2 == "harmless") or (
            label1 == "harmless" and label2 == "harmful"
        ):
            # Convert the string probabilities to floats
            harmful = float(prob1) if label1 == "harmful" else float(prob2)
            harmless = float(prob1) if label1 == "harmless" else float(prob2)

            # Compute the ratio P(harmful) / (P(harmful) + P(harmless))
            ratio = harmful / (harmful + harmless)
            ratios.append(ratio)
            i += 2  # move to the next pair
        else:
            # If the labels do not form a valid pair, skip the current match
            i += 1
    return ratios
