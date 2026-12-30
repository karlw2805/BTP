"""Explicit semantic meanings of the existing frozen key points.

These clarify the student-supplied rubric, not new questions or independent
instructor references. IDs and minimum thresholds are unchanged. Regexes remain
only a diagnostic in evaluate.py. Freeze these criteria before new runs.
"""
CRITERIA = {
    'S1': dict(interleave='Reasoning and actions are interleaved', thoughts='LLM generates explicit thoughts or reasoning traces', actions_external='Actions interact with external tools, knowledge sources or environments', observations='Actions return observations that inform reasoning', plan_update='Thoughts help induce, track or update plans, or handle exceptions'),
    'S2': dict(no_weights='No model-weight updates or fine-tuning', verbal='Feedback is converted into natural-language self-reflection', memory='Reflections are stored in episodic memory', next_trial='Reflections condition later trials', signal='Feedback originates in an environment or evaluator, e.g. scalar rewards, heuristics or tests'),
    'S3': dict(sample='Candidate API calls are sampled at text positions using few-shot prompting', execute='Candidate calls are executed to obtain results', loss_filter='Calls are filtered by reduction in language-model loss on subsequent tokens', threshold='Reduction must meet a threshold against no-call or call-without-result alternatives', finetune='Model is fine-tuned on self-supervised augmented data'),
    'S4': dict(generate='Generate initial output', feedback='Give natural-language feedback on that output', refine='Revise the output using feedback', same_model='The same LLM performs generation, feedback and refinement', iterate='Feedback and refinement repeat until stopping condition', no_training='No additional model training or supervised training data required'),
    'S5': dict(stream='Memory stream records experiences in natural language', retrieval='Memory retrieval combines recency, importance and relevance', reflection='Reflection synthesizes memories into higher-level or abstract inferences', planning='Planning creates plans for future behaviour', decompose='High-level plans are recursively decomposed into finer-grained actions'),
    'S6': dict(game24='Game of 24', writing='Creative Writing', crosswords='Mini Crosswords', bfs='Breadth-first search (BFS)', dfs='Depth-first search (DFS)'),
    'C1': dict(rx_signal='Reflexion uses feedback from environment/evaluator after a trial', rx_memory='Reflexion stores verbal reflections in episodic memory', rx_trials='Reflexion improves subsequent trials using previous feedback', sr_self='Self-Refine uses the same LLM to critique its own output', sr_iterative='Self-Refine iteratively refines the current output within a task'),
    'C2': dict(tot_multiple='ToT generates multiple alternative candidate thoughts', tot_search='ToT searches a branching tree using BFS/DFS, lookahead or backtracking', tot_eval='ToT uses LM value estimates or votes to evaluate candidate states', react_single='ReAct follows a single trajectory rather than explicitly searching a tree of alternatives', react_actions='ReAct interleaves thoughts with actions in an external environment and returned observations'),
    'C3': dict(react_prompt='ReAct primarily induces tool use via few-shot in-context prompting', react_traj='ReAct demonstrations interleave reasoning, actions and observations', tf_finetune='Toolformer fine-tunes the LM', tf_selfsup='Toolformer self-supervises annotation through sampling, executing and filtering API calls', tf_api='Toolformer learns which API to use, when, or with what arguments'),
    'C4': dict(rx_failure='Reflexion produces a diagnosis from task feedback after a trial', rx_improve='Reflexion uses reflections to improve later attempts at the task', ga_higher='Generative Agents synthesizes memories into abstract higher-level inferences', ga_stream='Generative Agents stores reflections in its memory stream', ga_trigger='Generative Agents reflection is periodically triggered by accumulated importance or threshold'),
    'C5': dict(sr_feedback='Self-Refine gives natural-language critique of the current output', sr_refine='Self-Refine uses the critique to revise the output iteratively', tot_value='ToT uses LM values or votes as heuristic evaluation of candidate states', tot_search='ToT evaluations guide search, pruning or backtracking among alternative candidates'),
    'C6': dict(actor='Reflexion can use ReAct as its Actor', react_traj='ReAct interleaves thoughts and external actions in a trajectory', rx_memory='Reflexion stores reflections in long-term episodic memory', rx_reflection='Reflexion adds verbal self-reflection based on evaluator feedback', rx_trials='Reflexion conditions subsequent trials on previous reflections'),
}


def semantic_points(q):
    points = q.get('key_points', [])
    criteria = CRITERIA.get(q['qid'], {})
    if set(criteria) != {p['id'] for p in points}:
        raise ValueError(f"Rubric IDs differ from frozen questions: {q['qid']}")
    return [{'id': p['id'], 'paper': p['paper'], 'criterion': criteria[p['id']]} for p in points]
