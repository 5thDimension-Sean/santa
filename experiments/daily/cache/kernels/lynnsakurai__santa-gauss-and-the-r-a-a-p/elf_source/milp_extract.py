

def cycles(choices,roots):
    state={};stack=[];position={};found=[]
    def visit(v):
        if state.get(v)==1:
            found.append(tuple(sorted(choices[x][0] for x in stack[position[v]:])))
            return
        if state.get(v)==2 or v not in choices:return
        state[v]=1;position[v]=len(stack);stack.append(v)
        _,r=choices[v]
        visit(r[2]);visit(r[3]);stack.pop();state[v]=2
    for root in sorted(roots):visit(root)
    return sorted(set(found))
