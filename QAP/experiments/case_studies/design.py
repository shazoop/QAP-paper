from shared import *

def prompts(split):
    dev=split=='development'
    frames=(['{name} checked the {obj}','{name} put away the {obj}'] if dev else
            ['{name} made a sketch of the {obj}','{name} returned with the {obj}','{name} quietly examined the {obj}','{name} pointed across the room at the {obj}','{name} had finally located the {obj}','{name} stopped to photograph the {obj}'])
    lex=([('Clara','box'),('Felix','clock')] if dev else [('Ruth','lantern'),('Owen','violin'),('Iris','telescope'),('Leon','suitcase')])
    rows=[]
    for t,template in enumerate(frames):
        for k,(name,obj) in enumerate(lex):
            stem=template.format(name=name,obj=obj)
            variants={'A':{'pronoun':stem+' because he','initial':stem+'. The','both':stem+'. He','neither':stem+' because a'},
                      'B':{'quote':stem+' and whispered, “ I','person':stem+' beside the man','fixed_quote':stem+' and whispered, “ He','fixed_narrative':stem+'. He'},
                      'fallback':{'following':stem+'? The','repeat':stem+'? ?','neutral':stem+'. The'}}
            for case,items in variants.items():
                for v,text in items.items():
                    ids=TOK.encode(text).ids
                    rows.append(dict(study=case,variant=v,split=split,family=f'{split}-{t}-{k}',text=text,ids=ids,position=len(ids)-1,token=TOK.decode(ids[-1:])))
    return rows
