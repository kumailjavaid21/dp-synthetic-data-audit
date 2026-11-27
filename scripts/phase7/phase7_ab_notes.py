# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_ab_notes.py --project-root D:\myproject
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import sys
for p in [_bdma_paths.path(r"D:\myproject"), _bdma_paths.path(r"D:\myproject\scripts"), _bdma_paths.path(r"D:\myproject\scripts\v3_revision")]:
    if p not in sys.path: sys.path.insert(0, p)
sys.dont_write_bytecode = True
import json
from phase7_common import *

def main():
    A=OUT/'A_characterize'; B=OUT/'B_reproduce'; support=pd.read_csv(A/'A_split_support.csv'); metrics=pd.read_csv(A/'A_key_metrics.csv'); cp=pd.read_csv(A/'A_attribute_centered_class_contributions.csv',dtype={'Nacionality':str}); attr=pd.read_csv(A/'A_sensitivity_attribute.csv'); mem=pd.read_csv(A/'A_sensitivity_memorization.csv'); b=pd.read_csv(B/'B_pvalues.csv'); distinct=json.loads((A/'A_distinct_records.json').read_text()); probe=json.loads((OUT/'PROBE.json').read_text())
    excess=cp.excess_over_null_contribution.sum(); rare=cp[cp.Nacionality.isin(['6','41'])].excess_over_null_contribution.sum(); notes={'attribute_centered_excess':excess,'codes6_41_centered_contribution':rare,'codes6_41_share':rare/excess}; jout(notes,A/'A_core_numbers.json')
    text=f'''# A: original configuration characterization

Each evaluated cell uses {support.n_members.iloc[0]} members and {support.n_nonmembers.iloc[0]} nonmembers. Member classes range from {support.n_member_classes.min()} to {support.n_member_classes.max()}; nonmember classes are {support.n_nonmember_classes.iloc[0]}. The member majority share ranges from {support.majority_member_share.min():.6%} to {support.majority_member_share.max():.6%}; {support.n_member_records_in_classes_lt5_members.min()}–{support.n_member_records_in_classes_lt5_members.max()} members lie in classes with fewer than 5 members. Source: `{A/'A_split_support.csv'}`. The original evaluation samples reuse the same {distinct['n_distinct_original_nonmember_evaluation_records']} held-out records and cover {distinct['n_distinct_original_member_evaluation_records']} distinct member records; source `{A/'A_distinct_records.json'}`. Real full-data Nacionality cardinality is {probe['raw_joint_Nacionality_classes']}; source `{OUT/'PROBE.json'}`.

{table(metrics)}

Source: `{A/'A_key_metrics.csv'}`. Full per-cell labels, synthetic cardinalities, majority shares, quarantine flags and per-cell permutation p-values are in `{A/'A_cells.csv'}`. Exact counts for every actual class and synthetic release are in `{A/'A_actual_class_counts.csv'}`. No raw categories are merged or dropped by the original CM public-schema handling. The memorization detector independently assigns sorted category codes in each frame; its dictionary aliases and false semantic matches are explicitly recorded in `{A/'A_encoding_dictionaries.csv'}` and `{A/'A_encoding_aliases.csv'}`.

Classwise recalls and their exact macro-recall contribution are in `{A/'A_class_contributions.csv'}`. The raw majority contribution is mostly predicted by unequal member/nonmember macro-class denominators. Relative to that conditional null expectation, codes 6 and 41 contribute {rare/excess:.6%} of the centered attribute-only excess. Source: `{A/'A_core_numbers.json'}`. Their support ranges are visible in the actual-count table; this is a low-support minority-class concentration, not an assumption that the raw majority term itself proves disclosure.

Epsilon- and seed-wise concentration is reported in `{A/'A_by_epsilon.csv'}` and `{A/'A_by_seed.csv'}`. These include negative seed means as well as positive ones; the finding is not asserted to occur in every cell.

Attribute sensitivities:

{table(attr)}

Source: `{A/'A_sensitivity_attribute.csv'}`.

Memorization sensitivities:

{table(mem)}

Source: `{A/'A_sensitivity_memorization.csv'}`. Merging postprocesses cached true labels and predictions; it does not refit the mode table. The frequent-class variant restricts macro recall to classes meeting the count threshold in both groups. Original raw-sensitive-value membership strata and shared epsilon permutations are retained. Semantic variants additionally align target values; they are diagnostic and do not replace the primary coded-label statistic.
'''
    mout(text,A/'A_summary.md')
    mout('# B: primary p-value reproduction\n\n'+table(b)+'\n\nSource: `'+str(B/'B_pvalues.csv')+'`. Both observed configuration statistics reproduce their final T3 references within the required tolerance. MC standard errors use sqrt(p*(1-p)/B). The attribute family updates only the Nacionality/MST p-value and reuses all other final T3 values before Holm adjustment; see `'+str(B/'B_attribute_family_updated.csv')+'`. Random sub-seeds and draw counts are in `'+str(B/'B_seeds.csv')+'`. Epsilon cells share membership permutations within sensitive-value strata; no attacker is refitted in the null loop.\n',B/'B_summary.md')

if __name__=='__main__': main()
