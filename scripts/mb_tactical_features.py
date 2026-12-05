"""Public, slot-symmetric descriptions of doubles commands and the two possible targets."""
import functools
import numpy as np
from poke_env.battle import Field, PokemonType, SideCondition, Weather
from poke_env.environment import DoublesEnv
from pokemon_rl.league import stat

PROTECT={"protect","detect","spikyshield","kingsshield","banefulbunker","silktrap","burningbulwark","obstruct"}
REDIRECT={"followme","ragepowder","allyswitch"}
PIVOT={"uturn","voltswitch","flipturn","partingshot","batonpass","teleport","chillyreception","shedtail"}
SETUP={"swordsdance","dragondance","nastyplot","calmmind","irondefense","bulkup","quiverdance","bellydrum","coaching","howl"}
SLOW={"icywind","electroweb","bulldoze","thunderwave","scaryface","rocktomb"}
GUARD={"wideguard","quickguard","craftyshield","matblock"}
STATUS={"spore","sleeppowder","willowisp","thunderwave","yawn","nuzzle","hypnosis","toxic"}
SPREAD={"ALL_ADJACENT","ALL_ADJACENT_FOES"}


def features(view,actions,phi):
    pairs=np.asarray(actions,dtype=np.int64)
    own=list(view.active_pokemon);foe=list(view.opponent_active_pokemon)
    rain=Weather.RAINDANCE in view.weather;sun=Weather.SUNNYDAY in view.weather
    tr=Field.TRICK_ROOM in view.fields
    psychic=Field.PSYCHIC_TERRAIN in view.fields
    tail=[SideCondition.TAILWIND in x for x in (view.side_conditions,view.opponent_side_conditions)]
    dead=[sum(p.fainted for p in t.values()) for t in (view.team,view.opponent_team)]
    def alive(p):return p is not None and not p.fainted
    def hp(p):return float(p.current_hp_fraction) if alive(p) else 0.

    @functools.lru_cache(None)
    def speed(p,side):
        if not alive(p):return 0.
        v=stat(p,"spe")*(2 if tail[side] else 1)
        if (sun and p.ability=="chlorophyll") or (rain and p.ability=="swiftswim"):v*=2
        if p.status and p.status.name=="PAR":v*=.5
        return v

    @functools.lru_cache(None)
    def damage(p,m,t,side):
        if not alive(p) or not alive(t) or m is None or m.category.name=="STATUS":return 0.
        typ=m.type;bp=m.base_power
        if m.id=="lastrespects":bp=50*(1+dead[side])
        elif m.id in ("eruption","waterspout","dragonenergy"):bp=150*hp(p)
        elif m.id=="weatherball" and (sun or rain):
            typ=PokemonType.FIRE if sun else PokemonType.WATER;bp=100
        elif m.id in ("ruination","superfang","naturesmadness"):return .5*hp(t)*float(m.accuracy)
        elif m.id in ("seismictoss","nightshade"):return 50/max(1,stat(t,"hp")) if t.damage_multiplier(typ)>0 else 0.
        if not typ or not bp:return 0.
        if m.id in ("fakeout","firstimpression") and not p.first_turn:return 0.
        physical=m.category.name=="PHYSICAL"
        attack=stat(p,"def" if m.id=="bodypress" else "atk" if physical else "spa")
        if m.id=="foulplay":attack=stat(t,"atk")
        defense=stat(t,"def" if physical or m.id in ("psyshock","psystrike","secretsword") else "spd")
        mult=t.damage_multiplier(typ)
        if m.id=="freezedry" and PokemonType.WATER in t.types:mult*=4.
        if (typ==PokemonType.GROUND and t.ability=="levitate" or
            typ==PokemonType.FIRE and t.ability in ("flashfire","wellbakedbody") or
            typ==PokemonType.WATER and t.ability in ("stormdrain","waterabsorb","dryskin") or
            typ==PokemonType.ELECTRIC and t.ability in ("lightningrod","voltabsorb","motordrive") or
            typ==PokemonType.GRASS and t.ability=="sapsipper"):mult=0.
        if m.priority>0 and psychic and PokemonType.FLYING not in t.types and t.ability!="levitate":mult=0.
        if typ in p.types:mult*=2. if p.ability=="adaptability" else 1.5
        if typ in (PokemonType.FIRE,PokemonType.WATER) and (rain or sun):mult*=1.5 if (typ==PokemonType.FIRE)==sun else .5
        if physical and p.status and p.status.name=="BRN" and p.ability!="guts":mult*=.5
        if physical and p.item=="choiceband" or not physical and p.item=="choicespecs":mult*=1.5
        if p.item=="lifeorb":mult*=1.3
        if p.ability in ("hugepower","purepower") and physical:mult*=2
        if m.target and m.target.name in SPREAD and all(alive(q) for q in (foe if side==0 else own)):mult*=.75
        return float(np.clip((.44*bp*attack/max(1,defense)+2)*.925*mult*float(m.accuracy)*m.expected_hits/max(1,stat(t,"hp")),0,2.))

    def incoming(mon,enemy,side=1):
        if not alive(mon) or not alive(enemy):return 0.
        return max((damage(enemy,m,mon,side) for m in enemy.moves.values()),default=0.)

    own_hp=np.array(list(map(hp,own)));foe_hp=np.array(list(map(hp,foe)))
    board=np.asarray([min(view.turn/12,2),dead[0]/4,dead[1]/4,own_hp.sum()/2,foe_hp.sum()/2,
        float(tr),*map(float,tail),float(sun),float(rain),float(psychic)],np.float32)
    command=[];hits=[];redirect=[];protect=[];foe_targets=[];kind_ids=[]
    for slot,p in enumerate(own):
        table={};effect_table={};target_table={};tags={}
        pressure=[incoming(p,f) for f in foe]
        for a in np.unique(pairs[:,slot]):
            mid="";move=None;bench=None;tgt=0
            if a in range(1,7):
                bench=list(view.team.values())[a-1]
            elif a>=7 and alive(p):
                order=DoublesEnv._action_to_order_individual(a,view,True,slot)
                candidate=order.order
                # The parser represents a forced recharge as a move without combat attributes.
                if hasattr(candidate,"base_power") and candidate.id!="recharge":move=candidate;mid=move.id;tgt=int(order.move_target)
            spread=bool(move and (getattr(move.target,"name","") in SPREAD or mid=="expandingforce" and psychic))
            attack=bool(move and move.category.name!="STATUS")
            directed=np.array([bool(move and alive(f) and (spread or tgt==j+1)) for j,f in enumerate(foe)])
            hit=np.array([damage(p,move,f,0)*on for f,on in zip(foe,directed,strict=True)])
            fast=np.asarray([bool(move and alive(f) and ((move.priority>0) or (move.priority==0 and ((speed(p,0)>speed(f,1))!=tr)))) for f in foe])
            on=np.flatnonzero(directed)
            threat=sum(pressure)
            target_hp=float(foe_hp[on].mean()) if len(on) else 0.
            target_threat=float(np.mean([max(incoming(x,foe[j]) for x in own) for j in on])) if len(on) else 0.
            marked=mid in PROTECT;follow=mid in REDIRECT;guard=mid in GUARD
            kind=[a==0,bench is not None,attack,bool(move and not attack),marked,follow,guard,mid=="fakeout",
                mid=="tailwind",mid=="trickroom",mid in SETUP,mid in SLOW,mid in PIVOT,mid in STATUS,
                mid=="helpinghand",mid=="encore",mid=="taunt",bool(move and move.heal),spread,bool(move and move.priority>0)]
            in_bench=sum(incoming(bench,f) for f in foe) if bench else 0.
            out_bench=max((incoming(f,bench,0) for f in foe),default=0.) if bench else 0.
            incoming_fast=sum(v for j,v in enumerate(pressure) if alive(foe[j]) and ((speed(foe[j],1)>speed(p,0))!=tr))
            numbers=[hp(p),hp(own[1-slot]),bool(p and p.first_turn),float(p.protect_counter or 0)/3 if p else 0.,
                threat,incoming_fast,in_bench,out_bench,tgt<0,target_hp,target_threat,
                (move.base_power/150 if move else 0), (float(move.accuracy) if move else 0),
                (move.priority/4 if move else 0),bool(27<=a<=46),hit.sum(),np.minimum(hit,foe_hp).sum(),
                np.minimum(hit,foe_hp)[fast].sum(),max(hit,default=0.),sum((hit>=foe_hp)&(foe_hp>0)),
                max((v/max(t,.08) for v,t in zip(hit,foe_hp,strict=True)),default=0.)]
            table[int(a)]=np.clip(np.asarray([*kind,*numbers],np.float32),-4,4)
            effect_table[int(a)]=hit;target_table[int(a)]=directed;tags[int(a)]=(marked,follow,kind)
        aa=pairs[:,slot]
        command.append(np.stack([table[x] for x in aa]));hits.append(np.stack([effect_table[x] for x in aa]))
        foe_targets.append(np.stack([target_table[x] for x in aa]))
        protect.append(np.array([tags[x][0] for x in aa]));redirect.append(np.array([tags[x][1] for x in aa]))
        kind_ids.append(np.array([tags[x][2] for x in aa],np.float32))
    a,b=hits;total=a+b
    cross=np.stack([np.minimum(total,foe_hp).sum(1),np.maximum(0,total-foe_hp).sum(1),
        ((total>=foe_hp)&(foe_hp>0)).sum(1),((np.maximum(a,b)<foe_hp)&(total>=foe_hp)&(foe_hp>0)).sum(1),
        (foe_targets[0]&foe_targets[1]).sum(1),np.minimum(a,b).sum(1),
        (a.sum(1)*protect[1]+b.sum(1)*protect[0]),(a.sum(1)*redirect[1]+b.sum(1)*redirect[0]),
        protect[0]&protect[1],redirect[0]|redirect[1],kind_ids[0][:,1]+kind_ids[1][:,1]],1)
    combined=np.concatenate([phi,cross,np.broadcast_to(board,(len(pairs),len(board)))],axis=1)
    return np.stack(command,axis=1).astype(np.float32),np.clip(combined,-6,6).astype(np.float32)

