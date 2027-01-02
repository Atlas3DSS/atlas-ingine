from copy import deepcopy
import json
from pathlib import Path
import pickle
import unittest

from atlas_learner import Session, cell, decode, path_delta, room, MAX

FIXTURES = json.loads(Path(__file__).with_name("fixtures.json").read_text())
SCOPE = FIXTURES[0]["scope"]


def session(**kwargs):
    return Session(ttl=4,capacity=3,enabled=True,**kwargs)


class Tests(unittest.TestCase):
    def test_pivot_increments(self):
        steps=[dict(dx=1,dy=4),dict(dx=7,dy=2)]
        self.assertEqual(path_delta(SCOPE,1,steps[:1])["floor"],-3)
        self.assertEqual(path_delta(SCOPE,1,steps)["floor"],2)
        self.assertEqual(path_delta(SCOPE,1,steps+[dict(dx=0,dy=2)])["state"],"U")
        with self.assertRaises(ValueError):
            path_delta(SCOPE,1,[dict(dx=MAX,dy=0)]*2)

    def test_wire(self):
        for v in FIXTURES:
            self.assertEqual(decode(json.dumps(v)),v)
        self.assertEqual([r["state"] for r in FIXTURES],list("TFBUUT"))
        self.assertEqual([r["all_positive"] for r in FIXTURES],[True]+[False]*5)

    def test_exact_bounds(self):
        row=cell(dict(scope=SCOPE,samples=[dict(seed=MAX,x=MAX,y=-MAX)]))
        self.assertEqual(row["floor"],2*MAX)
        self.assertEqual(row["samples"][0]["tax"],0)
        for i in (-MAX,0,MAX):
            for j in (-MAX,0,MAX):
                v=cell(dict(scope=SCOPE,samples=[dict(seed=0,x=i,y=j)]))["samples"][0]
                self.assertEqual(v["net"],v["gain"]-v["tax"])

    def test_reject_mutation(self):
        raw=json.dumps(FIXTURES[0])
        for v in [raw.replace('"scope":','"scope":0,"scope":'),
                  raw.replace('"support": true','"support": 1'),raw[:-1],raw+"[]",
                  raw.replace('"floor": 2','"floor": 2.0')]:
            with self.assertRaises(ValueError):
                decode(v)
        for key in FIXTURES[0]:
            bad=deepcopy(FIXTURES[0])
            del bad[key]
            with self.assertRaises(ValueError):
                decode(json.dumps(bad))
        for val in (True,None,1.0,-MAX-1,MAX+1,"5"):
            bad=deepcopy(FIXTURES[0])
            bad["samples"][0]["x"]=val
            with self.assertRaises(ValueError):
                decode(json.dumps(bad))

    def test_pair_scope(self):
        sample=dict(seed=1,x=3,y=2)
        for label in ("","a/b","u\nv","x"*65,"💻",None):
            with self.assertRaises(ValueError):
                cell(dict(scope=dict(SCOPE,task=label),samples=[]))
        for rows in ([sample,sample],[dict(sample,seed=-1)],
                     [dict(sample,seed=j) for j in range(257)]):
            with self.assertRaises(ValueError):
                cell(dict(scope=SCOPE,samples=rows))
        with self.assertRaises(ValueError):
            cell(dict(scope=dict(SCOPE,reference=SCOPE["challenger"]),samples=[]))

    def test_off(self):
        obj=object()
        s=Session(ttl=1,capacity=2)
        chosen,t=s.begin(None,None,obj,None)
        self.assertIs(chosen,obj)
        self.assertIsNone(t)
        self.assertFalse(s.observe(t,1,100,0,confirmed=True))

    def test_session_isolation(self):
        s,z=session(),session()
        for i in range(2):
            chosen,t=s.begin(SCOPE,i,"a","b")
            self.assertEqual(chosen,"a")
            self.assertFalse(z.observe(t,i,3,1,confirmed=True))
            self.assertTrue(s.observe(t,i,3,1,confirmed=True))
            self.assertFalse(s.observe(t,i+1,3,1,confirmed=True))
        self.assertEqual(z.begin(SCOPE,2,"a","b")[0],"a")
        self.assertEqual(s.begin(SCOPE,2,"a","b")[0],"b")
        self.assertEqual(s.begin(dict(SCOPE,anchor="other"),3,"a","b")[0],"a")
        self.assertEqual(s.begin(SCOPE,4,"a","b")[0],"a")
        with self.assertRaises(TypeError):
            pickle.dumps(s)

    def test_confirmation(self):
        s=session()
        for i,ok in enumerate((True,False,True)):
            ref,t=s.begin(SCOPE,i,0,1)
            self.assertEqual(ref,0)
            self.assertEqual(s.observe(t,1,3,1,confirmed=i!=1),i==0)
        self.assertEqual(s.begin(SCOPE,3,0,1)[0],0)

    def test_time_and_reset(self):
        s=session()
        _,stale=s.begin(SCOPE,0,0,1)
        _,fresh=s.begin(SCOPE,1,0,1)
        self.assertFalse(s.observe(stale,1,1,0,confirmed=True))
        self.assertTrue(s.observe(fresh,2,1,0,confirmed=True))
        with self.assertRaises(ValueError):
            s.begin(SCOPE,1,0,1)
        _,a=s.begin(SCOPE,2,0,1)
        s.observe(a,3,1,0,confirmed=True)
        self.assertEqual(s.begin(SCOPE,5,0,1)[0],1)
        choice,b=s.begin(SCOPE,6,0,1)
        self.assertEqual(choice,0)
        s.reset(enabled=True)
        self.assertFalse(s.observe(b,4,9,0,confirmed=True))
        self.assertEqual(s.begin(SCOPE,1,0,1)[0],0)

    def test_reserve_and_negative(self):
        s=session(confirmations=3,reserve=2)
        for i in range(5):
            pick,t=s.begin(SCOPE,i,0,1)
            self.assertEqual(pick,int(i==3))
            s.observe(t,i,4,2 if i==3 else 1,confirmed=True)
        self.assertEqual(room(8,1,2,4),1)
        self.assertEqual(room(8,1,2,6),-1)
        with self.assertRaises(ValueError):
            room(8,1,2,-1)


if __name__=="__main__":
    unittest.main()
