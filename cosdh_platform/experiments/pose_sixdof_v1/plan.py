AXES=('x','y','z','roll','yaw','pitch')


def case_plan(settings):
    def row(name,std=None,age=0,mode='collaborative',adapter='sixdof',inject=True):
        return dict(name=name,mode=mode,inject=inject,age=age,adapter=adapter,std={k:float((std or {}).get(k,0.)) for k in AXES})
    t=settings['representative_translation_std_m'];r=settings['representative_rotation_std_deg']
    planar=dict(x=t,y=t,yaw=r);full=dict(x=t,y=t,z=t,roll=r,yaw=r,pitch=r)
    rows=[row('clean',inject=False),row('ego',mode='ego',inject=False),row('zero6'),
          row('legacy_planar',planar,adapter='legacy'),row('planar_compat',planar)]
    for axis in ('z','roll','pitch'):
        rows.extend(row(f'{axis}_{v:g}',{axis:v}) for v in settings['levels'])
    rows += [row('x_only_0.2',dict(x=t)),row('y_only_0.2',dict(y=t)),
             row('xyz_0.2',dict(x=t,y=t,z=t)),row('rpy_0.5',dict(roll=r,yaw=r,pitch=r)),
             row('sixdof_mixed',full),row('age1_clean_pose',age=1,adapter='legacy'),
             row('age1_planar',planar,age=1,adapter='legacy'),row('age1_sixdof',full,age=1)]
    if len(rows)!=28 or len({c['name'] for c in rows})!=28:raise AssertionError('Declared six-DOF plan changed')
    return rows


def stage_plan(settings,stage):
    rows=case_plan(settings)
    if stage=='full':return rows
    names={'clean','ego','zero6','legacy_planar','planar_compat','z_0.2','roll_0.5','pitch_0.5','sixdof_mixed','age1_clean_pose','age1_sixdof'}
    return [r for r in rows if r['name'] in names]
