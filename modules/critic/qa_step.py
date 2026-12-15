"""MIT-licensed adaptation of Microsoft CRITIC's upstream QA critic_iter.

Origin: microsoft/ProphetNet@5cf70eb41cdaa1d8faa3e1265d95ee5792d49a53,
CRITIC/src/qa/critic.py, function critic_iter. See LICENSE and UPSTREAM.md.
"""

SEARCH_QUERY = "> Search Query:"
POSSIBLE_ANSWER = "most possible answer: "


def critic_iter(
    question,
    previous_cot,
    *,
    prompt_critic,
    google,
    use_tool,
    max_interaction,
    evidence_length=None,
):
    """Yield each upstream prompt and accept the corresponding raw completion."""

    # Construct context for verification, as in the original QA driver.
    context = f"Question: {question}\nProposed Answer: {previous_cot}\n\n"
    context += "What's the problem with the above answer?\n\n1. Plausibility:\n\n"
    prompt_critic += context

    exist_query = []
    exist_evidence = set()
    revised_cot = ""
    for idx in range(max_interaction):
        # The original llm() transport is supplied by the caller of the generator.
        res = yield prompt_critic
        res = res.lstrip(" ).:\n")

        # Case 1: search. The caller controls the only available evidence source.
        if SEARCH_QUERY in res:
            _, search_query = res.split(SEARCH_QUERY, 1)
            search_query = search_query.split("\n", 1)[0].strip()
            prompt_critic += res

            if use_tool:
                exist_query.append(search_query)
                for k in range(exist_query.count(search_query), 8):
                    search_res = google(search_query, topk=k)
                    if search_res["page"] not in exist_evidence:
                        exist_evidence.add(search_res["page"])
                        break

                context = (
                    f"> Evidence: [{search_res['title']}] "
                    f"{search_res['page'][:evidence_length]}\n\n"
                )
                if idx == max_interaction - 2:
                    context += f"Let's give the most possible answer.\n\nQuestion: {question}\nHere's "
            else:
                context = "> Evidence: "
            prompt_critic += context

        # Case 2: the revised answer terminates the interaction.
        elif POSSIBLE_ANSWER in res:
            _, revised_cot = res.split(POSSIBLE_ANSWER, 1)
            revised_cot = revised_cot.strip()
            break

        # Case 3: a critique or other intermediate output prompts a revision.
        else:
            if not res:
                break
            context = res
            context += (
                f"Let's give the most possible answer.\n\nQuestion: {question}\nHere's "
            )
            prompt_critic += context

    return revised_cot
