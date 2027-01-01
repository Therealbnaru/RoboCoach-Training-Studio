"""Provisional Override v0.2 SC2-SC5 screening, never a point total."""
def half_status(color, *, match_end, placed, exposed, midfield=None,
                robot_counts=None, seated=None, contact=None, setting=None):
    # placed requires a valid nesting chain and no shared socket.
    if match_end is not True:
        return 'preview only'
    if placed is False or exposed is False:
        return 'ineligible'
    if placed is not True or exposed is not True:
        return 'review placement or visibility'
    if color in ('red','blue'):
        return color
    if color != 'yellow':
        return 'review color'
    if midfield is True:
        if not isinstance(robot_counts,tuple) or len(robot_counts)!=2 or any(
                type(n) is not int or not 0<=n<=2 for n in robot_counts):
            return 'review midfield'
        red,blue=robot_counts
        return 'unowned' if red==blue else ('red' if red>blue else 'blue')
    if midfield is not False:
        return 'review zone'
    if seated is False or contact is True or setting=='yellow':
        return 'unowned'
    if seated is True and contact is False and setting in ('red','blue'):
        return setting
    return 'review toggle'


def screen(row):
    if row['event']=='Starship':
        return 'Skills preview only'
    if row['top']:
        return 'Check seating and contact at match end'
    if row['check']=='1':
        return 'Review count before scoring'
    colors=[c for c in ('red','blue','yellow') if int(row[c])]
    if not colors:
        return 'No visible halves'
    # All current WAVE samples are live. Show what evidence would be
    # required if the observed stack remained intact at the end.
    needs={half_status(c,match_end=True,placed=True,exposed=True,
                       midfield=row['target']=='center black') for c in colors}
    checks=['nesting','visibility']
    checks.extend(sorted(s[7:] for s in needs if s.startswith('review ')))
    return 'Live preview. At end check '+', '.join(checks)
