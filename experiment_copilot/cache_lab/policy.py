def decide(new, residents, space):
    """Admit, evicting least recently accessed units first."""
    return sorted(range(len(residents)), key=lambda i: residents[i]["idle"], reverse=True)
