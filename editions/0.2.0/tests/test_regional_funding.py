"""Mainland list prices, spend ceilings and transport incident protection."""
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import json
import tempfile
import unittest

from hlbench.funding import account, Book, CreditLimit, UNITS, money, ceiling
from hlbench.providers import PROVIDERS


class RegionalLedger(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.accounts = self.directory / 'dummy'
        self.accounts.write_text('QWEN_API_KEY=test-a\nDEEPSEEK_API_KEY=test-b\nOPENAI_API_KEY=test-c\nOPENAI_CREDIT_USD=10\n')
        self.accounts.chmod(0o600)
        self.rules = dict(cny_per_usd_10000=66998, pools={
            'DEEPSEEK':dict(currency='CNY', available='300'),
            'QWEN':dict(currency='CNY', available='280'),
            'OPENAI':dict(currency='USD', available='6.25')})
        self.cfg = self.directory/'funding-limits.json'
        self.cfg.write_text(json.dumps(self.rules))

    def test_limits_round_down(self):
        self.assertEqual(account(self.accounts, 'OPENAI', self.directory).limit, money('6.25'))
        self.assertEqual(account(self.accounts, 'OPENAI').limit, money(10))
        with self.assertRaises(ValueError):
            account(self.accounts, 'QWEN')
        for name, total in [('DEEPSEEK', 300), ('QWEN', 280)]:
            a = account(self.accounts, name, self.directory)
            self.assertEqual(a.limit, total * UNITS * 10000 // 66998)
            self.assertLessEqual(a.limit * 66998, total * UNITS * 10000)
            self.assertGreater((a.limit+1) * 66998, total * UNITS * 10000)
        self.rules['pools']['QWEN']['currency'] = 'USD'
        self.cfg.write_text(json.dumps(self.rules))
        with self.assertRaises(ValueError):
            account(self.accounts, 'QWEN', self.directory)

    def test_peak_and_cached(self):
        u = dict(input_tokens=1_000_000, output_tokens=1_000_000,
                 cached_tokens=500_000, cache_write_tokens=250_000)
        flash = PROVIDERS['flash']
        q = PROVIDERS['qwen']
        for hour,peak in [(0,False),(1,True),(3,True),(4,False),(6,True),(9,True),(10,False)]:
            stamp = int(datetime(2026,12,30,hour,tzinfo=timezone.utc).timestamp())
            self.assertEqual(flash.native_nanos(dict(u,created_utc_s=stamp)),9_020_000_000 if peak else 4_510_000_000)
        self.assertEqual(q.native_nanos(u),35_875_000_000)
        self.assertEqual(q.native_nanos(dict(u,cache_write_1h_tokens=250000)),37_750_000_000)
        for p in (q,flash):
            for data in [u,dict(input_tokens=1,output_tokens=0),dict(input_tokens=1,output_tokens=65536)]:
                exact = Decimal(p.native_nanos(data)) / Decimal("6.6998") / 1_000_000_000
                reported = Decimal(money(p.price(data))) / UNITS
                self.assertTrue(0 <= reported-exact < Decimal('0.0000001'))

    def test_hold_blocks_same_attempt_only(self):
        book = Book(self.directory)
        a = account(self.accounts,'QWEN',self.directory)
        for name in ('smoke-qwen','qwen-translation-1'):
            token = book.reserve(a,name,1,0.125)
            with self.assertRaises(RuntimeError):
                book.reserve(a,name,1,0.125)
            book.settle(token,None,'hold',{})
            with self.assertRaises(RuntimeError):
                book.reserve(a,name,1,0.125)
            book.settle(token,0.01,'completed',{})
            book.reserve(a,name,2,0.2)
        with self.assertRaises(CreditLimit):
            book.reserve(a,'qwen-rain-2',1,42)
