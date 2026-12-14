"""SCI format2-A resource count for TBS, gamma=0 per TS38.2148.1.3.2.
No polar encoder, SCI decoding error model or actual RE mapping simulation.
"""
from fractions import Fraction
import math
FIELDS_2A={'harq_process':4,'new_data':1,'redundancy_version':2,'source_id':8,
           'destination_id':16,'harq_feedback_indicator':1,'cast_type':2,'csi_request':1}
BETA=[Fraction(s) for s in ('1.125','1.25','1.375','1.625','1.75','2','2.25','2.5','2.875','3.125','3.5','4','5','6.25','8','10','12.625','15.875','20')]


def tbs_sci2_symbols(*,rate1024,beta_index,scaling,eligible_re):
    if not isinstance(beta_index,int) or not 0<=beta_index<len(BETA):raise ValueError('Reserved beta index')
    alpha=Fraction(str(scaling))
    if alpha not in (Fraction('.5'),Fraction('.65'),Fraction('.8'),Fraction(1)):raise ValueError('Unsupported sl-Scaling')
    if not isinstance(eligible_re,int) or eligible_re<1 or not 0<rate1024<=1024:raise ValueError('Invalid RE/rate')
    bits=sum(FIELDS_2A.values());crc=24;qm=2
    required=math.ceil(Fraction(bits+crc)*BETA[beta_index]/(qm*Fraction(rate1024,1024)))
    cap=math.ceil(alpha*eligible_re)
    return dict(sci2_payload_bits=bits,sci2_crc_bits=crc,sci2_qm=qm,beta_index=beta_index,
        beta=float(BETA[beta_index]),scaling=float(alpha),eligible_sci2_re=eligible_re,
        requested_symbols=required,cap_symbols=cap,gamma_for_tbs=0,
        sci2_symbols_for_tbs=min(required,cap),cap_active=cap<required)
