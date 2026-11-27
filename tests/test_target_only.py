import unittest
import numpy as np
from src.eligibility.target_only_adjudication import adjudicate_incident_targets, build_corrected_transitions

class TargetContractTests(unittest.TestCase):
    def test_synthetic_targets(self):
        e = np.array([[1,1,1],[1,1,1],[1,1,1],[1,1,1],[1,1,1],[0,0,0],[1,1,1],[-1,1,1],[0,1,1],[1,1,1]])
        y = np.array([[0,0,0],[1,1,0],[1,0,0],[1,0,0],[1,1,0],[0,0,0],[0,0,0],[0,0,0],[1,1,0],[1,0,0]])
        o = np.ones_like(e); o[6,0] = 0
        t = np.full(e.shape, np.nan)
        t[1,:2] = [2,1]; t[2,0] = 0; t[3,0] = 24; t[4,:2] = [2,2+0.5e-6]; t[8,:2] = [1,3]
        result = adjudicate_incident_targets(e,y,o,t)
        np.testing.assert_array_equal(result['next_event_label'], [0,2,-1,-1,-1,-1,-1,-1,2,-1])
        np.testing.assert_array_equal(result['adjudication_reason'], ['VALID_NO_EVENT','VALID_EVENT','POSITIVE_EVENT_OUTSIDE_HORIZON','POSITIVE_EVENT_OUTSIDE_HORIZON','EARLIEST_EVENT_TIE','NO_ELIGIBLE_CLINICAL_CANDIDATE','INCOMPLETE_OUTCOME_OBSERVATION','UNRESOLVED_TARGET_ELIGIBILITY','VALID_EVENT','NONFINITE_POSITIVE_EVENT_TIME'])
        self.assertNotIn('prediction_candidate_mask',result)
    def test_known_history_conflict(self):
        r = build_corrected_transitions([[1,-1,0]],[[1,1,1]],[[0,0,0]],[[1,1,1]],[[np.nan]*3])
        self.assertEqual(r['adjudication_reason'][0], 'HISTORY_ELIGIBILITY_CONFLICT')
        np.testing.assert_array_equal(r['prediction_candidate_mask'], [[True,False,True,True]])

if __name__ == '__main__':
    unittest.main()
