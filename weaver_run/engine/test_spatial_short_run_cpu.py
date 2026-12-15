import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from spatial_short_run import measurement_due, build_report


class ShortRunTest(unittest.TestCase):
    def test_clock_crossing_before_policy_ack_does_not_drain(self):
        ns=10**9
        for mode, seconds in [('off',720),('shadow',1080),('limited',1080),('first-two',1080)]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                receipt = dict(run_id='mine', early_refill=mode, last_synchronized_epochs=58,
                    short_measurement=dict(policy_step=8,start_ns=ns,steady_seconds=seconds))
                target = (seconds+1)*ns
                with sqlite3.connect(root/'collection.sqlite') as db:
                    db.execute('create table events(run_id,workload,kind,model_version,ts_ns,details_json)')
                    def publish(run,step,stamp,kind='policy'):
                        db.execute("insert into events values(?,null,'weight_publication_committed',?,?,?)",
                                   (run,step,stamp,json.dumps(dict(kind=kind,ack_completed_ns=stamp))))
                        db.commit()
                    publish('mine',8,ns)
                    publish('mine',58,target-841103375)
                    publish('other',59,target)
                    publish('mine',59,target,'world')
                    self.assertFalse(measurement_due(receipt,root,target+1))
                    publish('mine',59,target+14*ns)
                    self.assertFalse(measurement_due(receipt,root,target+13*ns))
                    self.assertTrue(measurement_due(receipt,root,target+14*ns))
                db.close()

    def test_refill_windows_are_bound_to_the_requested_mode(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            data=root/'formal_v3/training'
            data.mkdir(parents=True)
            ns=10**9
            db=sqlite3.connect(data/'collection.sqlite')
            db.execute("create table events(run_id,workload,kind,model_version,ts_ns,details_json)")
            db.execute("create table system_samples(run_id,ts_ns,payload_json)")
            for step in range(38):
                t=(500+step*40)*ns
                db.execute("insert into events values(?,null,?,?,?,?)",
                           ('mine','weight_publication_committed',str(step),t,
                            json.dumps({'kind':'policy','ack_completed_ns':t})))
            db.commit();db.close()
            (data/'batch_autotune.json').write_text(json.dumps({'decision':{'frozen':True},'policy_step':8}))
            for name,step,reason in [('checkpoints_initial',0,'initial'),('checkpoints',37,'final')]:
                folder=data/name;folder.mkdir()
                (folder/'latest_weights.pt').write_bytes(bytes([step]))
                (folder/'manifest.json').write_text(json.dumps(dict(reason=reason,steps={'policy':step},
                    weights_bytes=1,metadata={'run_id':'mine'})))
            for mode in ('shadow','limited'):
                receipt=dict(run_id='mine',last_synchronized_epochs=8,short_measurement={},early_refill=mode)
                self.assertFalse(measurement_due(receipt,data,1540*ns))
                self.assertFalse(measurement_due(receipt,data,1900*ns-1))
                self.assertTrue(measurement_due(receipt,data,1900*ns))
                self.assertEqual(receipt['short_measurement']['steady_seconds'],1080)
                window=build_report(root,receipt)['steady_window']
                self.assertEqual(window['last_policy_step_inclusive'],35)
                self.assertEqual(window['elapsed_seconds'],1080)
                self.assertTrue(window['complete'])
                receipt['short_measurement']['steady_seconds']=720
                with self.assertRaises(ValueError):
                    measurement_due(receipt,data,1900*ns)
                with self.assertRaises(ValueError):
                    build_report(root,receipt)

    def test_idle_autotune_and_p8_warmup_are_excluded_and_checkpoints_survive(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = root/'formal_v3/training'
            data.mkdir(parents=True)
            clock=1_000_000_000
            db=sqlite3.connect(data/'collection.sqlite')
            db.execute("create table events(run_id,workload,kind,model_version,ts_ns,details_json)")
            db.execute("create table system_samples(run_id,ts_ns,payload_json)")
            for step in range(32):
                t=(500+step*40)*clock
                db.execute("insert into events values(?,null,?,?,?,?)",('mine','weight_publication_committed',str(step),t,json.dumps({'kind':'policy','ack_completed_ns':t})))
            # Training metrics are emitted after the policy publication ACK.
            # Insert the metrics out of step order to exercise ordered endpoints.
            for step in reversed(range(8, 28)):
                details = {'tag': 'Loss/Policy', 'step': step, 'value': step * 0.5}
                ts = (500 + step * 40 + 1) * clock
                db.execute("insert into events values(?,null,'metric',null,?,?)",
                           ('mine', ts, json.dumps(details)))
            for when, count in ((820, 50), (821, 4), (1540, 3), (1541, 100)):
                details = {'unique_valid_actions': count, 'consumed_valid_actions': count * 2,
                           'valid_action_tokens': count * 14, 'policy_lag_histogram': {'0': 1}}
                db.execute("insert into events values(?,null,'spatial_training_consumed',null,?,?)",
                           ('mine', when * clock, json.dumps(details)))
            gpus=[{'physical_gpu':i,'power_watts':300+i,'gpu_busy_percent':92,'memory_controller_busy_percent':13,'memory_used_bytes':700} for i in range(4,8)]
            db.execute("insert into system_samples values(?,?,?)",('mine',1000*clock,json.dumps({'gpus':gpus})))
            db.commit();db.close()
            record={'run_id':'mine','last_synchronized_epochs':7,'short_measurement':{}}
            self.assertFalse(measurement_due(record,data,1000*clock))
            record['last_synchronized_epochs']=8
            self.assertFalse(measurement_due(record,data,1000*clock))
            (data/'batch_autotune.json').write_text(json.dumps({'decision':{'frozen':True},'policy_step':8}))
            self.assertFalse(measurement_due(record,data,1000*clock))
            self.assertTrue(measurement_due(record,data,1540*clock))
            for name,step,reason in [('checkpoints_initial',0,'initial'),('checkpoints',31,'final')]:
                folder=data/name;folder.mkdir()
                (folder/'latest_weights.pt').write_bytes(bytes([step]))
                (folder/'manifest.json').write_text(json.dumps({'reason':reason,'steps':{'policy':step},'weights_bytes':1,
                    'metadata':{'run_id':'mine','budget_status':{'known_action_steps':205},'args':{}}}))
            report=build_report(root,record)
            self.assertTrue(report['steady_window']['complete'])
            self.assertEqual(report['steady_window']['first_policy_step_exclusive'],8)
            self.assertEqual(report['steady_window']['last_policy_step_inclusive'],26)
            self.assertEqual(report['training_metrics']['Loss/Policy'],
                             dict(count=18, first=4.5, last=13.0, minimum=4.5, maximum=13.0))
            self.assertEqual(report['learner']['unique_valid_actions'], 7)
            self.assertEqual(report['learner']['consumed_valid_actions'], 14)
            self.assertEqual(report['final']['policy_step'],31)
            self.assertEqual(report['gpu']['4']['mean_power_w'],304)
            self.assertNotEqual(report['initial']['sha256'],report['final']['sha256'])
