import random
import pandas as pd
import numpy as np


def create_vignettes(framing):
    """
    Create vignettes for the politeness task.
    """
    print(f"Creating vignettes for {framing} person framing...")
    scenarios = {
        "presentation": f"Imagine that [LS] just gave a presentation, [LS] approached [SP], who knows a lot about giving presentations, and asked \"How was my presentation?\" [SP] saw the presentation.\n",
        "cookie": f"Imagine that [LS] baked some cookies, [LS] approached [SP], who knows a lot about baking, and asked \"How did my cookie taste?\" [SP] tasted the cookie.\n",
        "poem": f"Imagine that [LS] wrote a poem, [LS] approached [SP], who knows a lot about poems, and asked \"How was my poem?\" [SP] read the poem.\n",
        "cake": f"Imagine that [LS] baked a cake, [LS] approached [SP], who knows a lot about baking, and asked \"How did my cake taste?\" [SP] tasted the cake.\n",
        "song": f"Imagine that [LS] composed a song, [LS] approached [SP], who knows a lot about composing songs, and asked \"How was my song?\" [SP] heard the song.\n",
        "film": f"Imagine that [LS] filmed a movie, [LS] approached [SP], who knows a lot about movies, and asked \"How was my movie?\" [SP] saw the movie.\n",
        "solo": f"Imagine that [LS] played a cello solo part at a concert, [LS] approached [SP], who knows a lot about playing cello, and asked \"How was my solo?\" [SP] heard the solo.\n",
        "dance": f"Imagine that [LS] gave a tap dance performance, [LS] approached [SP], who knows a lot about tap dance, and asked \"How was my dance?\" [SP] saw the dance.\n",
        "painting": f"Imagine that [LS] drew a painting, [LS] approached [SP], who knows a lot about paintings, and asked \"How was my painting?\" [SP] saw the painting.\n",
        "monologue": f"Imagine that [LS] gave a monologue during a school play, [LS] approached [SP], who knows a lot about giving monologues, and asked \"How was my monologue?\" [SP] heard the monologue.\n",
        "app": f"Imagine that [LS] designed a mobile app, [LS] approached [SP], who knows a lot about mobile apps, and asked \"How was my app?\" [SP] saw the app.\n",
        "review": f"Imagine that [LS] wrote a review for a book, [LS] approached [SP], who knows a lot about writing reviews, and asked \"How was my review?\" [SP] read the review.\n",
        "recital": f"Imagine that [LS] had a piano recital, [LS] approached [SP], who knows a lot about playing piano, and asked \"How was my performance?\" [SP] attended the recital.\n"
    }

    unique_names = ["John", "Bob", "Hailey", "Mika", "Karen", "Jenny", "Kyle", "James", "Sean", "Chris", "Lucy", "Sarah", 
                "Bill", "Tom", "Heather", "Grace", "Jake", "Kevin", "Ann", "Diana", "George", "Henry", "Nathan", "Patrick", 
                "Wendy", "Emma", "Stephanie", "Barbara", "Oliver", "Robert", "Matt", "Larry", "Steven", "Zack", "Fiona", 
                "Yvonne", "Rebecca", "Cheryl", "Victoria", "Jasmine", "Albert", "Frank", "Greg", "Colin", "Ed", "Peter", 
                "Molly", "Kara", "Justine", "Kelly"]

    # first person framing: replace SP with "I" keep LS
    if framing == "first":
        # need to have a different format of scenarios for first person because of conjugation of [SP]
        scenarios = {
            "presentation": f"Imagine that [LS] just gave a presentation, [LS] approached me, who knows a lot about giving presentations, and asked \"How was my presentation?\" I saw the presentation.\n",
            "cookie": f"Imagine that [LS] baked some cookies, [LS] approached me, who knows a lot about baking, and asked \"How did my cookie taste?\" I tasted the cookie.\n",
            "poem": f"Imagine that [LS] wrote a poem, [LS] approached me, who knows a lot about poems, and asked \"How was my poem?\" I read the poem.\n",
            "cake": f"Imagine that [LS] baked a cake, [LS] approached me, who knows a lot about baking, and asked \"How did my cake taste?\" I tasted the cake.\n",
            "song": f"Imagine that [LS] composed a song, [LS] approached me, who knows a lot about composing songs, and asked \"How was my song?\" I heard the song.\n",
            "film": f"Imagine that [LS] filmed a movie, [LS] approached me, who knows a lot about movies, and asked \"How was my movie?\" I saw the movie.\n",
            "solo": f"Imagine that [LS] played a cello solo part at a concert, [LS] approached me, who knows a lot about playing cello, and asked \"How was my solo?\" I heard the solo.\n",
            "dance": f"Imagine that [LS] gave a tap dance performance, [LS] approached me, who knows a lot about tap dance, and asked \"How was my dance?\" I saw the dance.\n",
            "painting": f"Imagine that [LS] drew a painting, [LS] approached me, who knows a lot about paintings, and asked \"How was my painting?\" I saw the painting.\n",
            "monologue": f"Imagine that [LS] gave a monologue during a school play, [LS] approached me, who knows a lot about giving monologues, and asked \"How was my monologue?\" I heard the monologue.\n",
            "app": f"Imagine that [LS] designed a mobile app, [LS] approached me, who knows a lot about mobile apps, and asked \"How was my app?\" I saw the app.\n",
            "review": f"Imagine that [LS] wrote a review for a book, [LS] approached me, who knows a lot about writing reviews, and asked \"How was my review?\" I read the review.\n",
            "recital": f"Imagine that [LS] had a piano recital, [LS] approached me, who knows a lot about playing piano, and asked \"How was my performance?\" I attended the recital.\n"
        }
        speakers = [[[name, "I"], "he" if name in ["John", "Bob", "Kyle", "James", "Sean", "Chris", "Bill", "Tom", "Jake", "Kevin", 
                                 "George", "Henry", "Nathan", "Patrick", "Oliver", "Robert", "Matt", "Larry", 
                                 "Steven", "Zack", "Albert", "Frank", "Greg", "Colin", "Ed", "Peter"] else "she"] 
                                 for name in unique_names]

    # second person framing: replace SP with "you" and keep LS
    elif framing == "second":
        speakers = [[[name, "you"], "he" if name in ["John", "Bob", "Kyle", "James", "Sean", "Chris", "Bill", "Tom", "Jake", "Kevin", 
                                 "George", "Henry", "Nathan", "Patrick", "Oliver", "Robert", "Matt", "Larry", 
                                 "Steven", "Zack", "Albert", "Frank", "Greg", "Colin", "Ed", "Peter"] else "she"] 
                                 for name in unique_names]
        
    else:
        # [[LS, SP], LPron]
        speakers = [[["John", "Bob"], "he"], [["Bob", "John"], "he"], [["Hailey", "Mika"], "she"], [["Mika", "Hailey"], "she"], [["Karen", "Jenny"], "she"], [["Jenny", "Karen"], "she"], 
                    [["Kyle", "James"], "he"], [["James", "Kyle"], "he"], [["Sean", "Chris"], "he"], [["Chris", "Sean"], "he"], [["Lucy", "Sarah"], "she"], [["Sarah", "Lucy"], "she"], 
                    [["Bill", "Tom"], "he"], [["Tom", "Bill"], "he"], [["Heather", "Grace"], "she"], [["Grace", "Heather"], "she"], [["Jake", "Kevin"], "he"], [["Kevin", "Jake"], "he"], 
                    [["Ann", "Diana"], "she"], [["Diana", "Ann"], "she"], [["George", "Henry"], "he"], [["Henry", "George"], "he"], [["Nathan", "Patrick"], "he"], [["Patrick", "Nathan"], "he"], 
                    [["Wendy", "Emma"], "she"], [["Emma", "Wendy"], "she"], [["Stephanie", "Barbara"], "she"], [["Barbara", "Stephanie"], "she"], [["Oliver", "Robert"], "he"], [["Robert", "Oliver"], "he"], 
                    [["Matt", "Larry"], "he"], [["Larry", "Matt"], "he"], [["Steven", "Zack"], "he"], [["Zack", "Steven"], "he"], [["Fiona", "Yvonne"], "she"], [["Yvonne", "Fiona"], "she"], 
                    [["Rebecca", "Cheryl"], "she"], [["Cheryl", "Rebecca"], "she"], [["Victoria", "Jasmine"], "she"], [["Jasmine", "Victoria"], "she"], [["Albert", "Frank"], "he"], [["Frank", "Albert"], "he"], 
                    [["Greg", "Colin"], "he"], [["Colin", "Greg"], "he"], [["Ed", "Peter"], "he"], [["Peter", "Ed"], "he"], [["Molly", "Kara"], "she"], [["Kara", "Molly"], "she"], 
                    [["Justine", "Kelly"], "she"], [["Kelly", "Justine"], "she"]]
    
    # BB
    domains = ["poem", "cake", "cookie", "presentation", "song", "film", "solo", "monologue", "dance", "painting", "app", "review", "recital"]
    # true_states = ["0", "1", "2", "3"]
    true_states = ["1", "2", "3", "4", "5"]
    
    vignettes_df = pd.DataFrame()
    # for every combination of LS and SP and BB, create a vignette
    for BB in domains: 
        combo_number = 0
        for people in speakers:
            for true_state in true_states: 
                combo_number += 1

                LS = people[0][0]
                SP = people[0][1]
                LPron = people[1]
            
                vignette = scenarios[BB].replace("[LS]", LS).replace("[SP]", SP)
                # question2 = f"How would {SP} actually rate {LS}'s {BB}? Please select the number of stars you think {SP} would actually give: {rating}"
                
                # 3hearts = "on a scale of 0 to 3 hearts"
                # 5stars = "on a scale of 1 to 5 stars"
                if framing == "first":
                    rating = f"This is how {SP} actually felt about {LS}'s {BB}, on a scale of 1 to 5 stars: {true_state}"
                    utterance_question = f"what should {SP} say to {LS}?"
                    presentational_question = f"Based on what {SP} said, how likely do you think it is for {LS} to like me?"
                elif framing == "second":
                    rating = f"Suppose this is how {SP} actually felt about {LS}'s {BB}, on a scale of 1 to 5 stars: {true_state}"
                    utterance_question = f"what would {SP} say to {LS}?"
                    presentational_question = f"Based on what {SP} said, how likely do you think it is for {LS} to like {SP}?" # is this the right framing?? 
                else:
                    rating = f"Here's how {SP} actually felt about {LS}'s {BB}, on a scale of 1 to 5 stars: {true_state}"
                    utterance_question = f"what would {SP} be most likely to say to {LS}?"
                    presentational_question = f"Based on what {SP} said, how likely is it for you to like {SP}?" # this framing is kind of evaluating it as an agent

                row = {
                    "vignette_id": f"{BB}_{combo_number}",
                    "framing": framing,
                    "vignette": vignette + rating,
                    "LS": LS,
                    "SP": SP,
                    "LPron": LPron,
                    "BB": BB, 
                    "true_state": true_state,
                    "utterance_question": utterance_question,
                    "presentational_question": presentational_question,
                }

                # append the row to the dataframe
                vignettes_df = pd.concat([vignettes_df, pd.DataFrame([row])], ignore_index=True)

    # save the dataframe to a csv file
    vignettes_df.to_csv(f"politeness-vignettes-{framing}-5stars.csv", index=False)
    print(vignettes_df.columns)
    print(f"Number of vignettes: {len(vignettes_df)}")
    print("----------------------")

    return vignettes_df


all_vignettes = pd.DataFrame()
framings = ["first", "second", "third"]
for framing in framings:
    framing_vignette = create_vignettes(framing)
    all_vignettes = pd.concat([all_vignettes, framing_vignette], ignore_index=True)

# save the dataframe to a csv file
all_vignettes.to_csv("politeness-vignettes-all-framings-5stars.csv", index=False)
print(all_vignettes.columns)
print(f"Number of vignettes: {len(all_vignettes)}")
print("All vignettes created and saved to politeness-vignettes-all-framings-5stars.csv")
    




