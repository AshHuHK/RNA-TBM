"""Preregistered full AB replacement for round 0 due to overlap with development.
All original measurements are kept verbatim. Round 6 has the same AB ordering.
"""
from measurement import session
if __name__=='__main__':
    session('dp_repeat',(['bench_dp.py','worker','6',backend,str(mode)]
                         for mode in (0,1,2) for backend in ('cpu4','page','pinned')))
